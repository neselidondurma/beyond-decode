#!/usr/bin/env python3
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import make_scorer


def spearman_score(y_true, y_pred):
    rho = spearmanr(y_true, y_pred).correlation
    return 0.0 if np.isnan(rho) else rho


CUSTOM_SCORERS = {"spearman": make_scorer(spearman_score)}


def load_metric_spec(cv_cfg, task):
    task_cfg = cv_cfg[task]
    scoring = {}
    metric_from_scorer = []
    for metric_name, spec in task_cfg["metrics"].items():
        scorer_key = spec["scorer"]
        scoring[scorer_key] = CUSTOM_SCORERS.get(scorer_key, scorer_key)
        metric_from_scorer.append((scorer_key, metric_name, spec.get("sign", 1)))
    return scoring, metric_from_scorer, task_cfg["primary_metric"]
