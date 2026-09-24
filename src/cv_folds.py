#!/usr/bin/env python3
import random
from collections import defaultdict

DIAGNOSIS_MAP = {"AD": "AD", "CN": "HC", "HC": "HC"}


def subject_sort_key(subject_id):
    try:
        return (0, int(subject_id))
    except (TypeError, ValueError):
        return (1, str(subject_id))


def stratified_folds(subjects, n_splits, seed, fold_key="fold", one_based=False):
    by_diagnosis = defaultdict(list)
    for subject in subjects:
        by_diagnosis[subject["diagnosis"]].append(subject)

    rng = random.Random(seed)
    offset = 1 if one_based else 0
    assignments = []
    for diagnosis in sorted(by_diagnosis):
        members = sorted(by_diagnosis[diagnosis], key=lambda r: subject_sort_key(r["subject_id"]))
        if len(members) < n_splits:
            raise ValueError(
                f"Diagnosis {diagnosis} has only {len(members)} eligible subjects; "
                f"cannot create {n_splits} stratified folds"
            )
        rng.shuffle(members)
        assignments.extend(
            {**subject, fold_key: index % n_splits + offset}
            for index, subject in enumerate(members)
        )
    return sorted(assignments, key=lambda r: subject_sort_key(r["subject_id"]))
