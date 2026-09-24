#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cv_folds import stratified_folds  # noqa: E402


def build_cv_plan(subjects, n_outer, n_inner, seed):
    outer_assign = stratified_folds(subjects, n_outer, seed, fold_key="outer_fold")
    outer_fold_by_subject = {a["subject_id"]: a["outer_fold"] for a in outer_assign}
    outer_fold = np.array([outer_fold_by_subject[s["subject_id"]] for s in subjects])

    plan = []
    for outer_idx in range(n_outer):
        outer_test_idx = np.flatnonzero(outer_fold == outer_idx)
        outer_train_idx = np.flatnonzero(outer_fold != outer_idx)

        inner_subjects = [subjects[i] for i in outer_train_idx]
        inner_assign = stratified_folds(inner_subjects, n_inner, seed, fold_key="inner_fold")
        inner_fold_by_subject = {a["subject_id"]: a["inner_fold"] for a in inner_assign}
        inner_fold_local = np.array([inner_fold_by_subject[subjects[i]["subject_id"]] for i in outer_train_idx])

        inner_splits = [(np.flatnonzero(inner_fold_local != inner_idx),
                          np.flatnonzero(inner_fold_local == inner_idx))
                         for inner_idx in range(n_inner)]
        plan.append((outer_train_idx, outer_test_idx, inner_splits))
    return plan


def build_cv_plan_fixed_outer(subjects, outer_folds, n_inner, seed):
    outer_fold = np.asarray(outer_folds)
    fold_ids = sorted(set(int(f) for f in outer_fold))

    plan = []
    for outer_id in fold_ids:
        outer_test_idx = np.flatnonzero(outer_fold == outer_id)
        outer_train_idx = np.flatnonzero(outer_fold != outer_id)

        inner_subjects = [subjects[i] for i in outer_train_idx]
        inner_assign = stratified_folds(inner_subjects, n_inner, seed, fold_key="inner_fold")
        inner_fold_by_subject = {a["subject_id"]: a["inner_fold"] for a in inner_assign}
        inner_fold_local = np.array([inner_fold_by_subject[subjects[i]["subject_id"]] for i in outer_train_idx])

        inner_splits = [(np.flatnonzero(inner_fold_local != inner_idx),
                          np.flatnonzero(inner_fold_local == inner_idx))
                         for inner_idx in range(n_inner)]
        plan.append((outer_train_idx, outer_test_idx, inner_splits))
    return plan
