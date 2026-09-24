#!/usr/bin/env python3
import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "cross_validation"))
from cv_folds import stratified_folds                              # noqa: E402
from metric_specs import load_metric_spec                          # noqa: E402
from step9_steering import (estimate_direction, estimate_scale,     # noqa: E402
                            pairing_permutation_is_invariant)
from step11_common import (fail, git_commit, load_config,  # noqa: E402
                           resolve, sha256_of, write_json)

STAGE = "b"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def resolve_model(models_cfg_path, expect_class):
    entry = load_config(resolve(models_cfg_path))["models"]["classification"]
    if entry["class"] != expect_class:
        die(f"{models_cfg_path} defines class '{entry['class']}' for classification, "
            f"expected {expect_class}")
    cls = getattr(importlib.import_module("sklearn.linear_model"), entry["class"])
    return cls, entry["params"]


def load_embedding(npz_path, layer):
    with np.load(resolve(npz_path), allow_pickle=False) as z:
        emb = np.asarray(z["embeddings"], dtype=np.float64)
    if emb.shape != (25, 1024):
        die(f"{npz_path}: embeddings are {emb.shape}, expected (25, 1024)")
    if not np.isfinite(emb).all():
        die(f"{npz_path}: non-finite value")
    return emb[int(layer)]


def build_inner_splits(fold_of_row, n_inner):
    fold_of_row = np.asarray(fold_of_row)
    return [(np.flatnonzero(fold_of_row != i), np.flatnonzero(fold_of_row == i))
            for i in range(n_inner)]


def fit_final(X, y, fold_of_row, model_cls, param_grid, cv_cfg, stage=""):
    scoring, _, primary = load_metric_spec(cv_cfg, "classification")
    inner_splits = build_inner_splits(fold_of_row, cv_cfg["n_inner"])
    refined_grid = {f"model__{k}": v for k, v in param_grid.items()}
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", model_cls())])
    grid = GridSearchCV(pipeline, refined_grid, cv=inner_splits, scoring=scoring,
                        refit=primary, n_jobs=-1)
    grid.fit(X, y)
    return grid.best_estimator_, dict(grid.best_params_), float(grid.best_score_), primary


def save_model(estimator, path_pattern, save_kwargs, sidecar, model_rows, models_dir):
    path = resolve(Path(str(path_pattern).format(models_dir=models_dir, **save_kwargs)))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, path, compress=3)
    digest = sha256_of(path)
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, default=str))
    model_rows.append({**save_kwargs, "model_path": str(path.relative_to(REPO_ROOT)),
                       "sha256": digest, "size_bytes": path.stat().st_size})
    return path, digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, part, streams = cfg["input"], cfg["partition"], list(cfg["streams"])
    tgt = cfg["target"]
    fm = cfg["final_models"]
    cv_cfg = load_config(resolve(inp["cv_config"]))
    model_cls, param_grid = resolve_model(inp["models_config"], "LogisticRegression")

    out = cfg["outputs"]
    models_out = fm["outputs"]
    resolve(models_out["models_dir"]).mkdir(parents=True, exist_ok=True)
    resolve(models_out["directions_dir"]).mkdir(parents=True, exist_ok=True)

    folds = read_csv(inp["folds_csv"], "Step 2")
    if set(folds["partition"]) != {part["fit_on"]}:
        die(f"{inp['folds_csv']} contains partition(s) {sorted(set(folds['partition']))}, "
            f"expected only {part['fit_on']} -- folds_fixed.csv should be DEV-only by "
            f"construction")
    dev = folds[folds["partition"] == part["fit_on"]].copy()
    if len(dev) != int(part["fit_on_expected_n"]):
        die(f"{len(dev)} {part['fit_on']} participants, expected {part['fit_on_expected_n']}")
    participants = sorted(dev["participant_id"])
    diagnosis_of = dict(zip(dev["participant_id"], dev[tgt["column"]]))

    subject_dicts = [{"subject_id": p, "diagnosis": diagnosis_of[p]} for p in participants]
    inner_assign = stratified_folds(subject_dicts, cv_cfg["n_inner"], cv_cfg["seed"],
                                    fold_key="inner_fold")
    inner_fold_of_pid = {a["subject_id"]: a["inner_fold"] for a in inner_assign}
    print(f"[cohort] {len(participants)} {part['fit_on']} participants; one shared "
          f"{cv_cfg['n_inner']}-fold inner assignment (seed {cv_cfg['seed']}), "
          f"stratified by diagnosis, reused for every final fit below")

    man = read_csv(inp["feature_manifest_csv"], "Step 4")
    if (man["partition"] == part["forbidden_before_lock"]).any():
        n = int((man["partition"] == part["forbidden_before_lock"]).sum())
        print(f"[features] {n} {part['forbidden_before_lock']} row(s) in the manifest -- "
              f"excluded here and never read by this stage")
    man = man[man["partition"] == part["fit_on"]]

    def feature_path(stream, pid, condition):
        sub = man[(man["stream"] == stream) & (man["participant_id"] == pid)
                 & (man["condition"] == condition)]
        if len(sub) != 1:
            die(f"{len(sub)} manifest row(s) for {pid}/{stream}/{condition}, expected 1")
        return sub.iloc[0]["feature_path"]

    model_rows, direction_rows = [], []
    readout_layer = int(cfg["layers"]["readout_layer"])
    steering_layer = int(cfg["layers"]["steering_layer"])
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    fold_by_pid_row = np.array([inner_fold_of_pid[p] for p in participants])

    for stream in streams:
        print(f"\n[stream {stream}]")

        X_ad = np.stack([load_embedding(feature_path(stream, p, "ORIGINAL"), readout_layer)
                         for p in participants])
        y_ad = np.array([1 if diagnosis_of[p] == tgt["positive_class"] else 0
                         for p in participants])
        estimator, best_params, best_score, primary = fit_final(
            X_ad, y_ad, fold_by_pid_row, model_cls, param_grid, cv_cfg, STAGE)
        sidecar = {
            "stream": stream, "layer": readout_layer, "target": tgt["name"],
            "partition": part["fit_on"], "positive_class": tgt["positive_class"],
            "pipeline": "StandardScaler -> LogisticRegression",
            "selected_params": best_params, "inner_cv_primary_metric": primary,
            "inner_cv_primary_value": best_score,
            "fitted_on": f"all {len(participants)} {part['fit_on']} participants",
            "sklearn_version": sklearn.__version__, "git_commit": git_commit(),
        }
        path, digest = save_model(
            estimator, models_out["ad_path_pattern"], {"stream": stream},
            sidecar, model_rows, models_out["models_dir"])
        model_rows[-1].update({"model_kind": "ad_readout", "condition": "ORIGINAL",
                               "n_fit": len(participants), "selected_hyperparameter":
                               best_params.get("model__C"), "primary_metric": primary,
                               "primary_value": best_score})
        print(f"  AD readout      C={best_params.get('model__C')}  inner {primary}="
              f"{best_score:.3f}  -> {path}")

        for condition in conditions:
            rows_pid, rows_label = [], []
            for p in participants:
                rows_pid += [p, p]
                rows_label += [0, 1]
            X_nuis = np.stack(
                [load_embedding(feature_path(stream, p, "ORIGINAL" if lbl == 0 else condition),
                                readout_layer)
                 for p, lbl in zip(rows_pid, rows_label)])
            y_nuis = np.array(rows_label)
            fold_of_row = np.array([inner_fold_of_pid[p] for p in rows_pid])
            estimator, best_params, best_score, primary = fit_final(
                X_nuis, y_nuis, fold_of_row, model_cls, param_grid, cv_cfg, STAGE)
            sidecar = {
                "stream": stream, "layer": readout_layer, "condition": condition,
                "target": f"{condition}_vs_ORIGINAL", "partition": part["fit_on"],
                "positive_class": condition, "negative_class": "ORIGINAL",
                "scheme": "within_subject",
                "pipeline": "StandardScaler -> LogisticRegression",
                "selected_params": best_params, "inner_cv_primary_metric": primary,
                "inner_cv_primary_value": best_score,
                "fitted_on": f"{len(participants)} participants x 2 rows "
                             f"(ORIGINAL, {condition})",
                "sklearn_version": sklearn.__version__, "git_commit": git_commit(),
            }
            path, digest = save_model(
                estimator, models_out["nuisance_path_pattern"],
                {"stream": stream, "condition": condition}, sidecar, model_rows,
                models_out["models_dir"])
            model_rows[-1].update({"model_kind": "nuisance_decoder", "n_fit": len(rows_pid),
                                   "selected_hyperparameter": best_params.get("model__C"),
                                   "primary_metric": primary, "primary_value": best_score})
            print(f"  nuisance {condition:16s} C={best_params.get('model__C')}  "
                  f"inner {primary}={best_score:.3f}  -> {path}")

        H_ref = np.stack([load_embedding(feature_path(stream, p, "ORIGINAL"), steering_layer)
                          for p in participants]).astype(np.float64)
        for condition in conditions:
            H_int = np.stack(
                [load_embedding(feature_path(stream, p, condition), steering_layer)
                 for p in participants]).astype(np.float64)
            D = H_int - H_ref

            ok, inv_err = pairing_permutation_is_invariant(
                D, H_ref, H_int, 11129, stream, condition, atol=1e-9)
            if not ok:
                die(f"{stream}/{condition}: re-pairing changed the mean displacement by "
                    f"{inv_err:.3e} -- the displacement matrix is not paired within "
                    f"subject as intended")

            u, ddiag = estimate_direction(D, cfg, STAGE)
            s, sdiag = estimate_scale(D, u, cfg, STAGE)

            npz_path = resolve(Path(str(models_out["directions_pattern"]).format(
                directions_dir=models_out["directions_dir"], stream=stream, condition=condition)))
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                npz_path, u=u, s_k=np.array(s),
                participant_ids=np.array(participants),
                layer=np.array(steering_layer), stream=np.array(stream),
                condition=np.array(condition),
                orientation=np.array(cfg["direction"]["orientation"]),
                estimator=np.array(cfg["direction"]["estimator"]),
                scale_estimator=np.array(cfg["steering"]["scale"]["estimator"]),
            )
            direction_rows.append({
                "stream": stream, "condition": condition, "layer": steering_layer,
                "n_fit": len(participants), "u_norm": float(np.linalg.norm(u)),
                "s_k": s, "mean_displacement_norm": ddiag["mean_displacement_norm"],
                "direction_consistency": ddiag["train_direction_consistency"],
                "pairing_invariance_max_error": inv_err,
                "directions_npz": str(npz_path.relative_to(REPO_ROOT)),
                "sha256": sha256_of(npz_path),
            })
            print(f"  direction {condition:16s} s_k={s:8.3f}  "
                  f"consistency={ddiag['train_direction_consistency']:.3f}  -> {npz_path}")

    pd.DataFrame(model_rows).to_csv(resolve(models_out["model_index_csv"]), index=False)
    directions_summary = pd.DataFrame(direction_rows)
    directions_summary.to_csv(
        resolve(models_out["directions_dir"]) / "step11b_directions_summary.csv", index=False)

    write_json(models_out["run_metadata_json"], {
        "step": "step11b", "partition": part["fit_on"], "final_test_used": False,
        "n_dev": len(participants), "streams": streams, "conditions": conditions,
        "readout_layer": readout_layer, "steering_layer": steering_layer,
        "n_inner": cv_cfg["n_inner"], "inner_cv_seed": cv_cfg["seed"],
        "n_models_saved": len(model_rows), "n_directions_saved": len(direction_rows),
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
    })

    print(f"\n[step11b] OK -- {len(model_rows)} final models + {len(direction_rows)} "
          f"final directions, all fitted on {len(participants)} {part['fit_on']} "
          f"participants only. No {part['forbidden_before_lock']} row was read.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
