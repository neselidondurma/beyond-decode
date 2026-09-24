#!/usr/bin/env python3
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def layer_sweep_all_layers():
    path = REPO_ROOT / "config" / "layer_sweep_mode.yaml"
    if not path.exists():
        return False
    with open(path) as f:
        return bool((yaml.safe_load(f) or {}).get("sweep_all_layers", False))


def resolve_layers(cfg):
    if layer_sweep_all_layers():
        return list(range(int(cfg["layers"]["n_layers_in_npz"])))
    path = REPO_ROOT / "config" / "layer_sweep_mode.yaml"
    target = []
    if path.exists():
        with open(path) as f:
            target = (yaml.safe_load(f) or {}).get("target_layers", [])
    if target:
        return [int(l) for l in target]
    exp_ctrl = exp_control.load_exp_control(resolve(cfg["input"]["exp_control_config"]))
    return exp_control.exp3a_layers(exp_ctrl)


def apply_controls_on(cfg):
    nulls = cfg.get("nulls", {})
    if not bool(nulls.get("controls_on", True)):
        for key in ("sign_flip", "pairing_permutation", "random_direction",
                    "direction_generalization"):
            nulls[key]["enabled"] = False
    return cfg


def fail(stage, msg):
    print(f"\nSTEP 8{stage} FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def layer_id_of(cfg, layer):
    return cfg["layers"]["id_pattern"].format(index=int(layer))


def analysis_role_of(cfg, layer, primary_layer):
    return (cfg["layers"]["role_primary"] if int(layer) == int(primary_layer)
            else cfg["layers"]["role_other"])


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


def safe_cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0 or not np.isfinite(na) or not np.isfinite(nb):
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def rowwise_cosine(D, w, valid=None):
    D = np.asarray(D, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    nw = float(np.linalg.norm(w))
    norms = np.linalg.norm(D, axis=1)
    out = np.full(D.shape[0], np.nan, dtype=np.float64)
    ok = norms > 0
    if valid is not None:
        ok = ok & np.asarray(valid, dtype=bool)
    if nw > 0:
        out[ok] = (D[ok] @ w) / (norms[ok] * nw)
    return out


def near_zero_mask(norms, cfg):
    nz = cfg["geometry"]["near_zero_displacement"]
    norms = np.asarray(norms, dtype=np.float64)
    finite = norms[np.isfinite(norms)]
    median = float(np.median(finite)) if finite.size else 0.0
    floor = max(float(nz["abs_tol"]),
                float(nz["relative_tol_of_median_norm"]) * median)
    return norms > floor, floor, median


def _find_step(pipeline, class_name):
    hits = [(name, est) for name, est in pipeline.steps
            if type(est).__name__ == class_name]
    return hits


def load_readout(model_path, cfg, stage=""):
    import joblib

    rd = cfg["readout"]
    tgt = cfg["target"]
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
                    f"{rd['classifier_class']}, found {len(scalers)} and {len(classifiers)}; "
                    f"steps are {[type(e).__name__ for _, e in pipeline.steps]}")
    got = [type(est).__name__ for _, est in pipeline.steps]
    if got != list(rd["expect_pipeline"]):
        fail(stage, f"{model_path}: pipeline is {got}, config expects "
                    f"{rd['expect_pipeline']}. Step 8's w_eff derivation is only valid for "
                    f"that pipeline; a PCA or a selector between the two would invalidate it.")

    scaler = scalers[0][1]
    lr = classifiers[0][1]

    if rd.get("assert_scaler_affine", True) and not hasattr(scaler, "scale_"):
        fail(stage, f"{model_path}: the scaler has no scale_ -- it was fitted with "
                    f"with_std=False, so coef_ / scale_ is undefined")
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    if rd.get("assert_scale_strictly_positive", True) and not np.all(scale > 0):
        fail(stage, f"{model_path}: scaler.scale_ has {int((scale <= 0).sum())} "
                    f"non-positive entries; w_eff = coef_ / scale_ would divide by zero")
    mean = (np.asarray(scaler.mean_, dtype=np.float64)
            if getattr(scaler, "mean_", None) is not None else np.zeros_like(scale))

    classes = np.asarray(lr.classes_)
    if rd["orientation"].get("fail_if_not_binary", True) and classes.size != 2:
        fail(stage, f"{model_path}: {classes.size} classes; Experiment 3A is defined for a "
                    f"binary AD readout")
    ad_value = rd["orientation"]["ad_label_value"]
    if ad_value != tgt["positive_label_value"]:
        fail(stage, "readout.orientation.ad_label_value disagrees with "
                    "target.positive_label_value in the config")
    matches = [i for i, c in enumerate(classes) if str(c) == str(ad_value)]
    if len(matches) != 1:
        fail(stage, f"{model_path}: AD label value {ad_value!r} does not appear exactly once "
                    f"in classes_ = {classes.tolist()!r}. Step 8 will not guess which class "
                    f"is AD.")
    ad_index = matches[0]
    orientation = 1.0 if ad_index == 1 else -1.0

    coef = np.asarray(lr.coef_, dtype=np.float64).ravel() * orientation
    intercept = float(np.asarray(lr.intercept_, dtype=np.float64).ravel()[0]) * orientation

    w_eff = coef / scale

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
        "mean_": mean,
        "w_eff": w_eff,
        "w_eff_norm": float(np.linalg.norm(w_eff)),
        "coef_norm": float(np.linalg.norm(coef)),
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
    pred = readout["pipeline"].predict(H)
    ad_value = readout["classes_"][readout["ad_class_index"]]
    return np.asarray([1 if str(p) == str(ad_value) else 0 for p in pred], dtype=int)


def load_layer_embedding(npz_path, layer, cfg, stage=""):
    path = resolve(npz_path)
    with np.load(path, allow_pickle=False) as z:
        emb = np.asarray(z["embeddings"], dtype=cfg["geometry"]["dtype"])
        layer_ids = [str(x) for x in z["layer_ids"]] if "layer_ids" in z else None
    want = (cfg["layers"]["n_layers_in_npz"], cfg["layers"]["hidden_dim"])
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


def cluster_bootstrap_ci(values, units, cfg, seed_offset=0):
    boot = cfg["uncertainty"]["bootstrap"]
    values = np.asarray(values, dtype=np.float64)
    units = np.asarray(units)
    keep = np.isfinite(values)
    values, units = values[keep], units[keep]
    n_used = int(values.size)
    if n_used == 0:
        return float("nan"), float("nan"), float("nan"), 0
    point = float(np.mean(values))
    if not boot.get("enabled", True):
        return point, float("nan"), float("nan"), n_used

    uniq = np.unique(units)
    by_unit = {u: values[units == u] for u in uniq}
    rng = np.random.default_rng(int(boot["seed"]) + int(seed_offset))
    b = int(boot["n_resamples"])
    draws = np.empty(b, dtype=np.float64)
    idx = rng.integers(0, uniq.size, size=(b, uniq.size))
    for k in range(b):
        picked = np.concatenate([by_unit[uniq[j]] for j in idx[k]])
        draws[k] = picked.mean()
    alpha = 1.0 - float(boot["ci_level"])
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi), n_used


def empirical_p(observed, null_values, two_sided=True):
    null_values = np.asarray(null_values, dtype=np.float64)
    null_values = null_values[np.isfinite(null_values)]
    b = int(null_values.size)
    if b == 0 or not np.isfinite(observed):
        return float("nan"), 0, float("nan")
    if two_sided:
        count = int(np.sum(np.abs(null_values) >= abs(float(observed))))
    else:
        count = int(np.sum(null_values >= float(observed)))
    return (1.0 + count) / (b + 1.0), count, 1.0 / (b + 1.0)


def sign_flip_matrix(n, cfg, stream):
    sf = cfg["nulls"]["sign_flip"]
    seed = int(sf["seed"]) + (int(hashlib.sha256(stream.encode()).hexdigest()[:8], 16) % 100000
                              if sf.get("share_vector_across_family", True) else 0)
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0]), size=(int(sf["n_permutations"]), int(n)))


def write_json(path, obj):
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path
