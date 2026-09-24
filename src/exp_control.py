from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_CONTROL_PATH = REPO_ROOT / "config" / "exp2_3_control.yaml"


def load_exp_control(path=EXP_CONTROL_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def _as_list(value):
    return list(value) if isinstance(value, list) else [value]


def exp2_layers(exp_control):
    return _as_list(exp_control["layers"]["exp2_layers"])


def exp3a_layers(exp_control):
    return _as_list(exp_control["layers"]["exp3a_layers"])


def steering_layers(exp_control):
    return _as_list(exp_control["layers"]["steering_layer_k"])


def active_condition_ids(exp_control, concept=None):
    conds = exp_control["active_conditions"]
    ids = [cid for cid, c in conds.items() if c["active"]]
    if concept is not None:
        ids = [cid for cid in ids if conds[cid]["concept"] == concept]

    def sort_key(cid):
        c = conds[cid]
        if c["concept"] == "snr":
            return (1, -c["target_snr_db"])
        if c["concept"] == "reverberation":
            return (2, c["target_t60_sec"])
        return (0, 0.0)

    return sorted(ids, key=sort_key)


def active_intervention_ids(exp_control, concept=None):
    ref = exp_control["reference_condition"]
    return [cid for cid in active_condition_ids(exp_control, concept=concept)
            if cid != ref]


def condition_severity(exp_control, cid):
    return exp_control["active_conditions"][cid]["strength"]
