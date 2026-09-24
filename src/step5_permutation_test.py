#!/usr/bin/env python3
import argparse
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "cross_validation"))
from cv_plan import build_cv_plan_fixed_outer                  # noqa: E402
from ncv_classification import run_nested_cv_classification    # noqa: E402

warnings.filterwarnings("ignore")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5f FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                        text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def resolve_model(models_cfg_path, model_cfg):
    import importlib
    entry = load_config(models_cfg_path)["models"][model_cfg["from_models_config"]]
    if entry["class"] != model_cfg["expect_class"]:
        fail(f"{models_cfg_path} defines class '{entry['class']}' for "
             f"{model_cfg['from_models_config']}, but mcp/step5.md section 3 specifies "
             f"{model_cfg['expect_class']}")
    cls = getattr(importlib.import_module("sklearn.linear_model"), entry["class"])
    return cls, entry["params"]


def permutation_seed(base_seed, concept, stream, b):
    key = f"{concept}|{stream}|{b}".encode()
    return (int(base_seed) + zlib.crc32(key) + 2654435761 * int(b)) % (2 ** 32)


def permute_labels(y, groups, scheme, concept, stream, base_seed, b):
    rng = np.random.default_rng(permutation_seed(base_seed, concept, stream, b))
    y = np.asarray(y)
    groups = np.asarray(groups)
    uniq = np.array(sorted(set(groups.tolist())), dtype=groups.dtype)

    if scheme == "between_subject":
        label_of = {}
        for g in uniq:
            vals = set(y[groups == g].tolist())
            if len(vals) != 1:
                fail(f"concept '{concept}' is configured scheme=between_subject but group "
                     f"'{g}' carries {len(vals)} distinct labels {sorted(vals)}. A concept "
                     f"that varies within a subject must use scheme=within_subject.")
            label_of[g] = vals.pop()
        shuffled = [label_of[g] for g in uniq[rng.permutation(len(uniq))]]
        new_label_of = dict(zip(uniq.tolist(), shuffled))
        return np.array([new_label_of[g] for g in groups.tolist()], dtype=y.dtype)

    if scheme == "within_subject":
        out = y.copy()
        for g in uniq:
            idx = np.flatnonzero(groups == g)
            out[idx] = y[idx][rng.permutation(len(idx))]
        return out

    fail(f"unknown permutation scheme '{scheme}' for concept '{concept}' -- "
         f"section 13.3 defines between_subject and within_subject")


def assert_multiset_preserved(y, y_perm, concept, b):
    a = np.unique(y, return_counts=True)
    c = np.unique(y_perm, return_counts=True)
    if not (np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1])):
        fail(f"concept '{concept}' permutation {b} changed the label distribution "
             f"{dict(zip(a[0].tolist(), a[1].tolist()))} -> "
             f"{dict(zip(c[0].tolist(), c[1].tolist()))}. The test permutes the "
             f"existing labels; it never generates new ones.")


def enabled_concepts(perm_cfg):
    out = [(name, spec) for name, spec in perm_cfg["concepts"].items() if spec["enabled"]]
    if not out:
        fail("no concept in config/step5_probing.yaml section 13.4 is enabled")
    return out


def concept_rows_and_labels(concept, spec, index, stream, index_path):
    sub = index[index["stream"] == stream]
    source, col = spec["label_source"], spec["label_column"]

    if source == "probe_index":
        if col not in sub.columns:
            fail(f"concept '{concept}' wants column '{col}' from {index_path}, "
                 f"which has {list(sub.columns)}")
        y = sub[col].to_numpy()
    elif source == "feature_index_condition":
        if col not in sub.columns:
            fail(f"concept '{concept}' needs a '{col}' column in {index_path}. That "
                 f"column appears once Step 6 has generated the synthetic audio and "
                 f"Step 4 has extracted it -- config/step4_features.yaml still has "
                 f"{spec['requires_step4_conditions']} at enabled: false.")
        sub = sub[sub[col].isin(spec["conditions"])]
        y = (sub[col] == spec["positive_class"]).astype(int).to_numpy()
    else:
        fail(f"unknown label_source '{source}' for concept '{concept}'")

    present = sorted(set(y.tolist()))
    if len(present) != spec["n_classes"]:
        fail(f"concept '{concept}' declares n_classes={spec['n_classes']} but the data "
             f"holds {len(present)} distinct labels {present}")
    return sub, y


def load_features(sub, expect_shape, label):
    X = np.empty((len(sub), expect_shape[0], expect_shape[1]), dtype=np.float64)
    for i, path in enumerate(sub["feature_path"]):
        with np.load(resolve(path), allow_pickle=False) as z:
            X[i] = z["embeddings"]
    if not np.isfinite(X).all():
        fail(f"non-finite value in the {label} feature matrix")
    return X


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    perm = cfg["permutation"]
    if not perm["enabled"]:
        print("permutation.enabled is false in the config -- nothing to do")
        return

    inp, out, layers_cfg = cfg["input"], cfg["outputs"], cfg["layers"]
    pout, psh = perm["outputs"], perm["sharding"]
    streams = cfg["streams"]
    n_layers = layers_cfg["n_layers"]
    expect_shape = cfg["validation"]["assert_feature_shape"]

    cv_cfg = load_config(resolve(inp["cv_config"]))
    model_cls, param_grid = resolve_model(resolve(inp["models_config"]), cfg["model"])
    primary = cv_cfg[cfg["target"]["task"]][perm["statistic"]["metric_from_cv_config"]]
    base_seed = cv_cfg[perm["seed_from_cv_config"]]

    B = int(perm["n_permutations"])
    block_size = int(psh["block_size"])
    n_blocks = (B + block_size - 1) // block_size

    sign = cv_cfg[cfg["target"]["task"]]["metrics"][primary]["sign"]
    if perm["statistic"]["tail"] == "greater" and sign != 1:
        fail(f"statistic.tail is 'greater' but {primary} has sign={sign} in "
             f"{inp['cv_config']} -- higher is not better for that metric")

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    logger = logging.getLogger("step5perm")

    unit_dir = resolve(pout["unit_dir"])
    unit_dir.mkdir(parents=True, exist_ok=True)

    index_path = resolve(out["probe_index_csv"])
    if not index_path.exists():
        fail(f"{out['probe_index_csv']} not found -- run 01_build_probe_index.sh first")
    index = pd.read_csv(index_path).sort_values(["stream", "participant_id"])
    if (index["status"] != "ok").any():
        fail("the probe index contains non-ok rows -- 01 should have stopped the pipeline")
    if (index["partition"] != cfg["partition"]["use"]).any():
        fail(f"non-{cfg['partition']['use']} row in the probe index")

    obs_path = resolve(perm["statistic"]["observed_from"])
    if not obs_path.exists():
        fail(f"{perm['statistic']['observed_from']} not found -- run "
             f"03_aggregate_probe_results.sh first. The observed statistic is READ "
             f"from the aggregated results, never recomputed here.")
    observed = pd.read_csv(obs_path)
    observed = observed[(observed["condition"] == perm["statistic"]["observed_condition"])
                        & (observed["metric"] == primary)]
    if len(observed) != len(streams) * n_layers:
        fail(f"{perm['statistic']['observed_from']} holds {len(observed)} observed "
             f"{primary} rows for condition="
             f"{perm['statistic']['observed_condition']}, expected "
             f"{len(streams) * n_layers}")

    concepts = enabled_concepts(perm)
    units = [(cname, s, l, blk)
             for cname, _ in concepts
             for s in streams
             for l in range(n_layers)
             for blk in range(n_blocks)]
    mine = units[args.shard::args.num_shards] if psh["stride"] else \
        units[args.shard * len(units) // args.num_shards:
              (args.shard + 1) * len(units) // args.num_shards]

    def unit_path(cname, stream, layer, blk):
        return resolve(pout["unit_pattern"].format(
            concept=cname, stream=stream,
            layer_id=layers_cfg["id_pattern"].format(index=layer), block=blk))

    if psh["skip_existing_units"]:
        todo = [u for u in mine if not unit_path(*u).exists()]
    else:
        todo = list(mine)

    logger.info("shard %d/%d: %d of %d units, %d already on disk, %d to run "
                "(B=%d in %d blocks of %d)",
                args.shard, args.num_shards, len(mine), len(units),
                len(mine) - len(todo), len(todo), B, n_blocks, block_size)
    if not todo:
        logger.info("nothing to do")
        return

    spec_by_name = dict(concepts)
    started = time.time()
    host, commit = platform.node(), git_commit()

    cache = {}
    for cname, stream in sorted({(c, s) for c, s, _, _ in todo}):
        spec = spec_by_name[cname]
        sub, y = concept_rows_and_labels(cname, spec, index, stream, index_path)
        X_all = load_features(sub, expect_shape, f"{cname}/{stream}")
        groups = sub[perm["group_column"]].to_numpy()
        outer_fold = sub["outer_fold"].to_numpy()

        if perm["assert_one_outer_fold_per_group"]:
            for g in set(groups.tolist()):
                folds_here = set(outer_fold[groups == g].tolist())
                if len(folds_here) != 1:
                    fail(f"group '{g}' spans outer folds {sorted(folds_here)} -- all rows "
                         f"of one participant must sit in the same CV fold")

        subjects = [{"subject_id": p, "diagnosis": d}
                    for p, d in zip(sub["participant_id"], sub["diagnosis"])]
        fold_ids = sorted(int(f) for f in set(outer_fold))
        plan = build_cv_plan_fixed_outer(subjects, outer_fold,
                                          cv_cfg["n_inner"], cv_cfg["seed"])
        for pos, (tr, te, inner) in enumerate(plan):
            if set(tr) & set(te):
                fail(f"outer fold {fold_ids[pos]}: train and test overlap")
            for j, (itr, ival) in enumerate(inner):
                if set(itr) & set(ival) or max(list(itr) + list(ival)) >= len(tr):
                    fail(f"outer fold {fold_ids[pos]} inner {j}: split escapes OUTER_TRAIN")
        cache[(cname, stream)] = (X_all, y, groups, plan, fold_ids)
        logger.info("%s/%s: n=%d, %d outer folds, labels %s",
                    cname, stream, len(y), len(fold_ids),
                    dict(zip(*[a.tolist() for a in np.unique(y, return_counts=True)])))

    for cname, stream, layer, blk in todo:
        X_all, y, groups, plan, fold_ids = cache[(cname, stream)]
        spec = spec_by_name[cname]
        layer_id = layers_cfg["id_pattern"].format(index=layer)
        X = X_all[:, layer, :]
        lo, hi = blk * block_size, min((blk + 1) * block_size, B)

        rows = []
        t_block = time.time()
        for b in range(lo, hi):
            y_perm = permute_labels(y, groups, spec["scheme"], cname, stream, base_seed, b)
            if perm["assert_label_distribution_preserved"]:
                assert_multiset_preserved(y, y_perm, cname, b)

            t0 = time.time()
            cv_rows = run_nested_cv_classification(
                X, y_perm, model_cls, param_grid, cv_cfg, plan, layer, cname, logger,
                condition=f"permuted_{b:05d}", sample_ids=None, outer_fold_ids=fold_ids)

            fold_vals = {r["outer_fold"]: r["value"] for r in cv_rows
                         if r["split"] == "outer_test" and r["metric"] == primary}
            n_expected = perm["statistic"]["n_folds_expected"]
            if len(fold_vals) != n_expected:
                fail(f"{cname}/{stream}/{layer_id} permutation {b}: {len(fold_vals)} "
                     f"outer-test folds, expected {n_expected}")
            ordered = [fold_vals[k] for k in sorted(fold_vals)]

            rows.append({
                "concept": cname, "stream": stream, "layer": layer, "layer_id": layer_id,
                "permutation": b, "block": blk, "block_size": block_size,
                "metric": primary,
                "statistic": float(np.mean(ordered)),
                "n_folds": len(ordered),
                "fold_values": ";".join(f"{v:.6f}" for v in ordered),
                "elapsed_sec": round(time.time() - t0, 2),
                "host": host, "git_commit": commit,
            })

        path = unit_path(cname, stream, layer, blk)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".csv.partial")
        pd.DataFrame(rows)[pout["unit_columns"]].to_csv(tmp, index=False)
        tmp.replace(path)
        logger.info("%s/%s/%s block %d (perm %d..%d): %d permutations in %.1fs -> %s",
                    cname, stream, layer_id, blk, lo, hi - 1, len(rows),
                    time.time() - t_block, path.name)

    print()
    print(f"shard {args.shard}: {len(todo)} unit(s) in {round(time.time() - started, 1)}s")
    print(f"  nulls = {pout['unit_dir']}/")


if __name__ == "__main__":
    main()
