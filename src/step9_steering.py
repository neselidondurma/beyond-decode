#!/usr/bin/env python3
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import exp_control  # noqa: E402


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(stage, msg):
    print(f"\n[step9{stage}] FAILED: {msg}\n", file=sys.stderr)
    sys.exit(1)


def layer_sweep_all_layers():
    path = REPO_ROOT / "config" / "layer_sweep_mode.yaml"
    if not path.exists():
        return False
    with open(path) as f:
        return bool((yaml.safe_load(f) or {}).get("sweep_all_layers", False))


def shared_target_layers():
    path = REPO_ROOT / "config" / "layer_sweep_mode.yaml"
    if not path.exists():
        return []
    with open(path) as f:
        return [int(l) for l in (yaml.safe_load(f) or {}).get("target_layers", [])]


def layer_candidates(cfg):
    primary_k = int(cfg["steering"]["layer_k"])
    target = shared_target_layers()
    if target:
        return sorted(set([primary_k] + target))
    sweep = cfg.get("exploratory_layer_sweep", {})
    enabled = bool(sweep.get("enabled", False)) or layer_sweep_all_layers()
    if not enabled:
        return [primary_k]
    return sorted(set([primary_k] + [int(l) for l in sweep.get("layers", [])]))


def apply_exp_control(cfg):
    exp_ctrl = exp_control.load_exp_control(resolve(cfg["input"]["exp_control_config"]))
    cfg["steering"]["layer_k"] = exp_control.steering_layers(exp_ctrl)[0]
    cfg["steering"]["readout_layer"] = exp_ctrl["layers"]["readout_layer"]
    cfg["direction"]["layer"] = cfg["steering"]["layer_k"]
    cfg["direction"]["reference_condition"] = exp_ctrl["reference_condition"]
    cfg["direction"]["conditions"] = exp_control.active_intervention_ids(exp_ctrl)
    if "realistic_noise_calibration" in cfg:
        rcfg = cfg["realistic_noise_calibration"]
        rcfg["reference_condition"] = exp_ctrl["reference_condition"]
        rcfg["conditions"] = exp_control.active_intervention_ids(exp_ctrl)
    return cfg


def apply_controls_on(cfg):
    ctrl = cfg.get("controls", {})
    if not bool(ctrl.get("controls_on", True)):
        for key in ("random_direction", "shuffled_nuisance", "random_orthogonal"):
            if key in ctrl:
                ctrl[key]["enabled"] = False
    return cfg


def is_primary_layer(cfg, k):
    return int(k) == int(cfg["steering"]["layer_k"])


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def sha256_of(path):
    return hashlib.sha256(resolve(path).read_bytes()).hexdigest()


def write_json(path, obj):
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))


def layer_id_of(cfg, layer):
    return cfg["steering"]["layer_id_pattern"].format(index=int(layer))


def analysis_role_of(cfg, layer):
    return "primary" if int(layer) == int(cfg["steering"]["layer_k"]) else "exploratory"


def alpha_band_of(cfg, alpha):
    bands = cfg["steering"]["alpha_interpretation_bands"]
    lo, hi = [float(x) for x in bands["within_protocol_scale"]]
    a = float(alpha)
    if a == 0.0:
        return "zero"
    return "within_protocol_scale" if lo <= a <= hi else "beyond_protocol_scale"


def _find_step(pipeline, class_name):
    return [(name, est) for name, est in pipeline.steps
            if type(est).__name__ == class_name]


def load_readout(model_path, cfg, stage=""):
    import joblib

    rd, tgt = cfg["readout"], cfg["target"]
    path = resolve(model_path)
    if not path.exists():
        fail(stage, f"frozen model {model_path} not found -- Step 5 must have run first")
    pipeline = joblib.load(path)

    if not hasattr(pipeline, "steps"):
        fail(stage, f"{model_path} is a {type(pipeline).__name__}, not a fitted Pipeline")

    scalers = _find_step(pipeline, rd["scaler_class"])
    classifiers = _find_step(pipeline, rd["classifier_class"])
    if len(scalers) != 1 or len(classifiers) != 1:
        fail(stage, f"{model_path}: expected exactly one {rd['scaler_class']} and one "
                    f"{rd['classifier_class']}, found {len(scalers)} and "
                    f"{len(classifiers)}; steps are "
                    f"{[type(e).__name__ for _, e in pipeline.steps]}")
    got = [type(est).__name__ for _, est in pipeline.steps]
    if got != list(rd["expect_pipeline"]):
        fail(stage, f"{model_path}: pipeline is {got}, config expects "
                    f"{rd['expect_pipeline']}")

    scaler, lr = scalers[0][1], classifiers[0][1]

    if rd.get("assert_scaler_affine", True) and not hasattr(scaler, "scale_"):
        fail(stage, f"{model_path}: the scaler has no scale_ -- it was fitted with "
                    f"with_std=False")
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    if rd.get("assert_scale_strictly_positive", True) and not np.all(scale > 0):
        fail(stage, f"{model_path}: scaler.scale_ has {int((scale <= 0).sum())} "
                    f"non-positive entries")

    classes = np.asarray(lr.classes_)
    if rd["orientation"].get("fail_if_not_binary", True) and classes.size != 2:
        fail(stage, f"{model_path}: {classes.size} classes; Experiment 3B is defined "
                    f"for a binary AD readout")
    ad_value = rd["orientation"]["ad_label_value"]
    if ad_value != tgt["positive_label_value"]:
        fail(stage, "readout.orientation.ad_label_value disagrees with "
                    "target.positive_label_value in the config")
    matches = [i for i, c in enumerate(classes) if str(c) == str(ad_value)]
    if len(matches) != 1:
        fail(stage, f"{model_path}: AD label value {ad_value!r} does not appear exactly "
                    f"once in classes_ = {classes.tolist()!r}. Step 9 will not guess "
                    f"which class is AD.")
    ad_index = matches[0]
    orientation = 1.0 if ad_index == 1 else -1.0

    coef = np.asarray(lr.coef_, dtype=np.float64).ravel() * orientation
    intercept = float(np.asarray(lr.intercept_, dtype=np.float64).ravel()[0]) * orientation

    return {
        "path": str(model_path),
        "pipeline": pipeline,
        "scaler": scaler,
        "classifier": lr,
        "classes_": classes.tolist(),
        "ad_class_index": int(ad_index),
        "ad_orientation_sign": float(orientation),
        "coef_ad": coef,
        "intercept_ad": intercept,
        "scale_": scale,
        "w_eff": coef / scale,
        "w_eff_norm": float(np.linalg.norm(coef / scale)),
        "coordinate_system": rd["coordinate_system"],
        "pipeline_description": rd["pipeline_description"],
    }


def ad_logit(readout, H):
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    return readout["ad_orientation_sign"] * readout["pipeline"].decision_function(H)


def ad_probability(readout, H):
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    return readout["pipeline"].predict_proba(H)[:, readout["ad_class_index"]]


def ad_prediction(readout, H):
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    ad_value = readout["classes_"][readout["ad_class_index"]]
    return np.asarray([1 if str(p) == str(ad_value) else 0
                       for p in readout["pipeline"].predict(H)], dtype=int)


def load_layer_embedding(npz_path, layer, cfg, stage=""):
    st = cfg["steering"]
    path = resolve(npz_path)
    with np.load(path, allow_pickle=False) as z:
        emb = np.asarray(z["embeddings"], dtype=cfg["direction"]["dtype"])
        layer_ids = [str(x) for x in z["layer_ids"]] if "layer_ids" in z else None
    want = (int(st["n_hidden_states"]), int(st["hidden_dim"]))
    if emb.shape != want:
        fail(stage, f"{npz_path}: embeddings are {emb.shape}, expected {want}")
    if layer_ids is not None:
        expect = layer_id_of(cfg, layer)
        if layer_ids[int(layer)] != expect:
            fail(stage, f"{npz_path}: row {layer} is labelled {layer_ids[int(layer)]!r}, "
                        f"expected {expect!r} -- the layer axis has been reordered")
    v = emb[int(layer)]
    if not np.isfinite(v).all():
        fail(stage, f"{npz_path}: non-finite value in layer {layer}")
    return v


def estimate_direction(D_train, cfg, stage=""):
    dcfg = cfg["direction"]
    D = np.asarray(D_train, dtype=dcfg["dtype"])
    if D.ndim != 2 or D.shape[0] == 0:
        fail(stage, f"displacement matrix has shape {D.shape}; expected (n_train, D) "
                    f"with n_train > 0")
    if not np.isfinite(D).all():
        fail(stage, "non-finite value in the outer-train displacement matrix")

    if dcfg["estimator"] != "mean":
        fail(stage, f"direction.estimator is {dcfg['estimator']!r}; only 'mean' is "
                    f"implemented, and the estimator is locked before outcomes are "
                    f"examined -- changing it is a protocol change, not a parameter")
    dbar = D.mean(axis=0)

    norm = float(np.linalg.norm(dbar))
    if not norm > 0:
        fail(stage, "the mean outer-train displacement is the zero vector; there is no "
                    "direction to steer along")
    u = dbar / norm

    if dcfg.get("assert_unit_norm", True):
        err = abs(float(np.linalg.norm(u)) - 1.0)
        if err > float(dcfg["unit_norm_atol"]):
            fail(stage, f"||u|| deviates from 1 by {err:.3e}")

    row_norms = np.linalg.norm(D, axis=1)
    signed_proj = D @ u
    with np.errstate(invalid="ignore", divide="ignore"):
        per_subject_cos = np.where(row_norms > 0, signed_proj / row_norms, np.nan)

    return u, {
        "n_train": int(D.shape[0]),
        "mean_displacement_norm": norm,
        "displacement_norm_median": float(np.median(row_norms)),
        "displacement_norm_mean": float(row_norms.mean()),
        "train_direction_consistency": float(np.nanmean(per_subject_cos)),
        "mean_norm_over_median_norm": float(norm / np.median(row_norms))
        if np.median(row_norms) > 0 else float("nan"),
        "train_delta_norm": row_norms,
        "train_signed_projection": signed_proj,
        "train_cosine_to_mean": per_subject_cos,
    }


def estimate_scale(D_train, u, cfg, stage=""):
    scfg = cfg["steering"]["scale"]
    if scfg["estimator"] != "median_abs_projection":
        fail(stage, f"steering.scale.estimator is {scfg['estimator']!r}; only "
                    f"'median_abs_projection' is implemented")
    D = np.asarray(D_train, dtype=cfg["direction"]["dtype"])
    proj = D @ np.asarray(u, dtype=cfg["direction"]["dtype"])
    s = float(np.median(np.abs(proj)))
    if scfg.get("assert_strictly_positive", True) and not s > float(scfg["min_scale"]):
        fail(stage, f"steering scale s_k = {s:.3e} is not above min_scale "
                    f"{scfg['min_scale']:.3e}; alpha would be meaningless")
    return s, {
        "s_k": s,
        "projection_signed_mean": float(proj.mean()),
        "projection_abs_median": s,
        "projection_quantiles": {
            str(q): float(np.quantile(np.abs(proj), q))
            for q in cfg["direction"]["calibration"]["quantiles"]
        },
        "fraction_positive_projection": float((proj > 0).mean()),
    }


def leave_one_out_scale(D_train, cfg, stage=""):
    D = np.asarray(D_train, dtype=cfg["direction"]["dtype"])
    n = D.shape[0]
    if n < 3:
        return float("nan")
    total = D.sum(axis=0)
    proj = np.empty(n, dtype=np.float64)
    for i in range(n):
        m = (total - D[i]) / (n - 1)
        norm = np.linalg.norm(m)
        proj[i] = np.nan if norm == 0 else float(D[i] @ (m / norm))
    return float(np.nanmedian(np.abs(proj)))


def _seed_for(base_seed, *parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return (int(base_seed) + int.from_bytes(h[:4], "big")) % (2**32)


def random_directions(n_draws, dim, base_seed, *parts):
    rng = np.random.default_rng(_seed_for(base_seed, *parts))
    G = rng.standard_normal((int(n_draws), int(dim)))
    return G / np.linalg.norm(G, axis=1, keepdims=True)


def random_orthogonal_directions(n_draws, u, base_seed, *parts, tol=1e-6):
    u = np.asarray(u, dtype=np.float64)
    rng = np.random.default_rng(_seed_for(base_seed, *parts))
    G = rng.standard_normal((int(n_draws), u.shape[0]))
    G_perp = G - np.outer(G @ u, u)
    U = G_perp / np.linalg.norm(G_perp, axis=1, keepdims=True)
    max_cos = float(np.max(np.abs(U @ u)))
    if max_cos >= tol:
        raise ValueError(
            f"random_orthogonal_directions: orthogonality violated, "
            f"max |u_rand . u| = {max_cos:.3e} >= tol {tol:.3e} "
            f"(parts={parts})")
    return U


def deranged_permutation(n, base_seed, *parts, max_tries=10_000):
    if n < 2:
        raise ValueError("a derangement needs at least two elements")
    rng = np.random.default_rng(_seed_for(base_seed, *parts))
    for _ in range(max_tries):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
    raise RuntimeError(f"no derangement found for n={n} in {max_tries} tries")


def shuffled_nuisance_directions(D_train, n_draws, base_seed, *parts, dtype=np.float64):
    D = np.asarray(D_train, dtype=dtype)
    rng = np.random.default_rng(_seed_for(base_seed, *parts))
    out = np.empty((int(n_draws), D.shape[1]), dtype=dtype)
    for b in range(int(n_draws)):
        eps = rng.choice(np.array([-1.0, 1.0]), size=D.shape[0])
        dbar = (eps[:, None] * D).mean(axis=0)
        norm = np.linalg.norm(dbar)
        if not norm > 0:
            raise RuntimeError("a shuffled-nuisance draw averaged to the zero vector")
        out[b] = dbar / norm
    return out


def pairing_permutation_is_invariant(D_train, h_ref, h_int, base_seed, *parts, atol=1e-9):
    D = np.asarray(D_train, dtype=np.float64)
    perm = deranged_permutation(D.shape[0], base_seed, *parts)
    permuted_mean = (np.asarray(h_int, dtype=np.float64)[perm]
                     - np.asarray(h_ref, dtype=np.float64)).mean(axis=0)
    err = float(np.abs(permuted_mean - D.mean(axis=0)).max())
    return err <= atol, err


def cluster_bootstrap_ci(frame, value_col, cfg, seed_offset=0,
                         allow_multiple_streams=False, stage=""):
    import pandas as pd

    boot = cfg["uncertainty"]["bootstrap"]
    unit_col = boot["cluster_unit"]

    if not isinstance(frame, pd.DataFrame):
        fail(stage, "cluster_bootstrap_ci takes a DataFrame and a column name; passing "
                    "bare arrays would make the clustering unit the caller's business")
    if unit_col not in frame.columns:
        fail(stage, f"the bootstrap unit column {unit_col!r} is not in the frame "
                    f"(columns: {list(frame.columns)}). The bootstrap will NOT fall back "
                    f"to resampling rows -- that would silently narrow every interval.")
    if value_col not in frame.columns:
        fail(stage, f"{value_col!r} is not in the frame")
    if frame[unit_col].isna().any():
        fail(stage, f"{int(frame[unit_col].isna().sum())} row(s) have no {unit_col}")

    if "partition" in frame.columns:
        forbidden = cfg["partition"]["forbidden"]
        if (frame["partition"] == forbidden).any():
            fail(stage, f"{int((frame['partition'] == forbidden).sum())} {forbidden} row(s) "
                        f"reached the bootstrap")
    if "stream" in frame.columns and not allow_multiple_streams:
        streams = sorted(frame["stream"].unique())
        if len(streams) > 1:
            fail(stage, f"the frame carries streams {streams}. One person appears in both, "
                        f"so pooling them would enter that person as two independent "
                        f"clusters. Bootstrap each stream separately, or pass "
                        f"allow_multiple_streams=True and say why.")
    if "outer_fold" in frame.columns:
        spread = frame.groupby(unit_col)["outer_fold"].nunique()
        straddlers = spread[spread > 1]
        if len(straddlers):
            fail(stage, f"{len(straddlers)} participant(s) carry more than one outer_fold "
                        f"(e.g. {list(straddlers.index[:3])}) -- the frozen split has moved")

    values = frame[value_col].to_numpy(dtype=np.float64)
    units = frame[unit_col].to_numpy()
    finite = np.isfinite(values)
    n_dropped = int((~finite).sum())
    values, units = values[finite], units[finite]

    info = {
        "cluster_unit": unit_col,
        "n_rows": int(values.size),
        "n_units": int(np.unique(units).size),
        "n_non_finite_dropped": n_dropped,
        "n_resamples": int(boot["n_resamples"]),
        "ci_level": float(boot["ci_level"]),
        "mean": float(values.mean()) if values.size else float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
    }
    if not boot.get("enabled", True) or values.size == 0:
        return info

    uniq = np.unique(units)
    index_of = {u: np.flatnonzero(units == u) for u in uniq}
    rng = np.random.default_rng(int(boot["seed"]) + int(seed_offset))
    means = np.empty(int(boot["n_resamples"]), dtype=np.float64)
    for b in range(means.size):
        picked = rng.choice(uniq, size=uniq.size, replace=True)
        means[b] = values[np.concatenate([index_of[u] for u in picked])].mean()

    tail = (1.0 - float(boot["ci_level"])) / 2.0
    info["ci_low"] = float(np.quantile(means, tail))
    info["ci_high"] = float(np.quantile(means, 1.0 - tail))
    return info


def bootstrap_self_test(cfg):
    import pandas as pd

    rng = np.random.default_rng(20260906)
    n_subj, n_rows, sd = 40, 7, 1.0
    per_subject = rng.normal(0.0, sd, n_subj)
    frame = pd.DataFrame({
        cfg["uncertainty"]["bootstrap"]["cluster_unit"]:
            np.repeat([f"p{i:03d}" for i in range(n_subj)], n_rows),
        "value": np.repeat(per_subject, n_rows),
    })
    local = {"uncertainty": {"bootstrap": dict(cfg["uncertainty"]["bootstrap"],
                                               n_resamples=2000)},
             "partition": cfg["partition"]}
    info = cluster_bootstrap_ci(frame, "value", local)
    width = info["ci_high"] - info["ci_low"]
    expected = 2 * 1.96 * sd / np.sqrt(n_subj)
    if info["n_units"] != n_subj:
        raise AssertionError(f"bootstrap saw {info['n_units']} units, expected {n_subj}")
    if not 0.6 * expected < width < 1.6 * expected:
        raise AssertionError(
            f"bootstrap CI width {width:.3f} is not the clustered width "
            f"(~{expected:.3f}); it looks like rows were resampled instead of people")
    return {"n_units": info["n_units"], "n_rows": info["n_rows"],
            "ci_width": float(width), "expected_clustered_width": float(expected)}


class Report:

    def __init__(self):
        self.lines = []
        self.checks = []

    def say(self, text=""):
        self.lines.append(text)
        print(text)

    def check(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        return bool(ok)

    def skip(self, name, detail=""):
        self.checks.append((name, None, detail))

    @property
    def passed(self):
        return all(ok for _, ok, _ in self.checks if ok is not None)

    def render_checks(self):
        for name, ok, detail in self.checks:
            mark = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
            self.say(f"  {mark}  {name:<58} {detail}")


def empirical_p(observed, null_values, two_sided=True):
    null_values = np.asarray(null_values, dtype=np.float64)
    B = null_values.size
    if B == 0:
        return float("nan")
    if two_sided:
        count = int(np.sum(np.abs(null_values) >= abs(float(observed))))
    else:
        count = int(np.sum(null_values >= float(observed)))
    return (1.0 + count) / (B + 1.0)
