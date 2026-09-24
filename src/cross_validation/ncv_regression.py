#!/usr/bin/env python3
import json
import sys
from pathlib import Path

from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric_specs import load_metric_spec, spearman_score  # noqa: E402


def compute_metrics(y_true, y_pred):
    return {"r2": r2_score(y_true, y_pred), "spearman_rho": spearman_score(y_true, y_pred),
            "mae": mean_absolute_error(y_true, y_pred)}


def run_nested_cv_regression(X, y, model_cls, param_grid, cv_cfg, cv_plan, layer, target_name, logger,
                              condition="real", sample_ids=None, outer_fold_ids=None,
                              predictions_out=None, models_out=None):
    scoring, metric_from_scorer, primary = load_metric_spec(cv_cfg, "regression")
    refined_grid = {f"model__{k}": v for k, v in param_grid.items()}
    rows = []

    for plan_pos, (outer_train_idx, outer_test_idx, inner_splits) in enumerate(cv_plan):
        outer_idx = plan_pos if outer_fold_ids is None else outer_fold_ids[plan_pos]
        X_train_outer, X_test_outer = X[outer_train_idx], X[outer_test_idx]
        y_train_outer, y_test_outer = y[outer_train_idx], y[outer_test_idx]

        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model_cls())])
        grid = GridSearchCV(pipeline, refined_grid, cv=inner_splits, scoring=scoring,
                             refit=primary, return_train_score=True, n_jobs=-1)
        grid.fit(X_train_outer, y_train_outer)
        cv_res = grid.cv_results_

        for cand_idx, params in enumerate(cv_res["params"]):
            params_key = json.dumps(params, default=str, sort_keys=True)
            for inner_idx in range(len(inner_splits)):
                for scorer_key, metric_name, sign in metric_from_scorer:
                    train_val = cv_res[f"split{inner_idx}_train_{scorer_key}"][cand_idx] * sign
                    val_val = cv_res[f"split{inner_idx}_test_{scorer_key}"][cand_idx] * sign
                    rows.append({"layer": layer, "target": target_name, "outer_fold": outer_idx,
                                 "inner_fold": inner_idx, "split": "inner_train",
                                 "params": params_key, "metric": metric_name, "value": train_val})
                    rows.append({"layer": layer, "target": target_name, "outer_fold": outer_idx,
                                 "inner_fold": inner_idx, "split": "inner_val",
                                 "params": params_key, "metric": metric_name, "value": val_val})

        best_params_key = json.dumps(grid.best_params_, default=str, sort_keys=True)
        pred_test = grid.best_estimator_.predict(X_test_outer)
        outer_metrics = compute_metrics(y_test_outer, pred_test)
        for _, metric_name, _ in metric_from_scorer:
            rows.append({"layer": layer, "target": target_name, "outer_fold": outer_idx,
                         "inner_fold": "final", "split": "outer_test",
                         "params": best_params_key, "metric": metric_name, "value": outer_metrics[metric_name]})

        if predictions_out is not None:
            for local, global_idx in enumerate(outer_test_idx):
                predictions_out.append({
                    "sample_id": None if sample_ids is None else sample_ids[global_idx],
                    "layer": layer, "target": target_name, "outer_fold": outer_idx,
                    "condition": condition, "params": best_params_key,
                    "y_true": float(y_test_outer[local]), "y_pred": float(pred_test[local]),
                })

        if models_out is not None:
            models_out.append({
                "layer": layer, "target": target_name, "outer_fold": outer_idx,
                "condition": condition, "params": best_params_key,
                "best_params": dict(grid.best_params_),
                "n_train": int(len(outer_train_idx)), "n_test": int(len(outer_test_idx)),
                "estimator": grid.best_estimator_,
                "primary_metric": primary, "primary_value": float(outer_metrics[primary]),
            })

        logger.info("layer=%d target=%s outer_fold=%d condition=%s best_params=%s %s=%.3f",
                    layer, target_name, outer_idx, condition, grid.best_params_, primary,
                    outer_metrics[primary])

    for row in rows:
        row["condition"] = condition
    return rows
