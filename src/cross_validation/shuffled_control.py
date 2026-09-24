#!/usr/bin/env python3
import zlib

import numpy as np
import pandas as pd


def shuffled_target(y, target_name, task, shuffle_seed):
    target_seed = (shuffle_seed + zlib.crc32(target_name.encode())) % (2 ** 32)
    rng = np.random.default_rng(target_seed)
    if task == "classification":
        y_shuffled = y.copy()
        rng.shuffle(y_shuffled)
        return y_shuffled
    return rng.permutation(y)


def check_shuffled_control(summary_df, targets, primary_metric_by_task, chance_bound_by_task, logger, out_csv):
    rows = []
    for target in targets:
        task = target["task"]
        primary = primary_metric_by_task[task]
        bound = chance_bound_by_task[task]
        chance = 0.0 if task == "regression" else 0.5

        sub = summary_df[(summary_df.target == target["name"]) & (summary_df.metric == primary)]
        real_mean = sub[sub.condition == "real"]["mean"].mean()
        shuffled_mean = sub[sub.condition == "shuffled"]["mean"].mean()
        looks_like_chance = bool(shuffled_mean <= bound)

        rows.append({"target": target["name"], "metric": primary, "chance_value": chance,
                     "real_mean": real_mean, "shuffled_mean": shuffled_mean,
                     "chance_bound": bound, "looks_like_chance": looks_like_chance})

        log_fn = logger.info if looks_like_chance else logger.warning
        log_fn("shuffled-control check target=%s %s: real=%.3f shuffled=%.3f "
               "(chance~%.2f, bound=%.2f) -> %s",
               target["name"], primary, real_mean, shuffled_mean, chance, bound,
               "OK" if looks_like_chance else "ABOVE CHANCE BOUND -- inspect for leakage")

    pd.DataFrame(rows).to_csv(out_csv, index=False)
