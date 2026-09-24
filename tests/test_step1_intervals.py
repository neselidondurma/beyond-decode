#!/usr/bin/env python3
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import step1_intervals as si

TOL = 0.001

PASSED, FAILED = [], []


def check(name, got, want):
    if got == want:
        PASSED.append(name)
    else:
        FAILED.append((name, got, want))


def timeline(duration, vad, par, inv, has_inv, labels, **kw):
    rows = si.build_timeline(duration, vad, par, inv, has_inv, labels, TOL, **kw)
    return [(round(r["start_time"], 3), round(r["end_time"], 3), r["label"])
            for r in rows]


def test_spec_cases(L):
    check("spec1_vad_negative_is_sil",
          timeline(1.0, [], [], [], False, L),
          [(0.0, 1.0, L["silence"])])

    check("spec2_train_par",
          timeline(6.0, [(2, 5)], [(1, 6)], [], False, L),
          [(0.0, 2.0, L["silence"]), (2.0, 5.0, L["participant"]),
           (5.0, 6.0, L["silence"])])

    check("spec3_train_inferred_int",
          timeline(8.0, [(6, 8)], [(1, 3)], [], False, L),
          [(0.0, 6.0, L["silence"]), (6.0, 8.0, L["interviewer"])])

    check("spec4_test_int",
          timeline(9.0, [(6, 8)], [], [(5, 9)], True, L),
          [(0.0, 6.0, L["silence"]), (6.0, 8.0, L["interviewer"]),
           (8.0, 9.0, L["silence"])])

    check("spec5_test_err",
          timeline(8.0, [(6, 8)], [(1, 3)], [(3, 4)], True, L),
          [(0.0, 6.0, L["silence"]), (6.0, 8.0, L["error"])])

    check("spec6_split_at_speaker_boundary",
          timeline(8.0, [(2, 8)], [(2, 5)], [(5, 8)], True, L),
          [(0.0, 2.0, L["silence"]), (2.0, 5.0, L["participant"]),
           (5.0, 8.0, L["interviewer"])])

    check("spec7_silence_inside_broad_par",
          timeline(10.0, [(1, 4), (5, 10)], [(1, 10)], [], False, L),
          [(0.0, 1.0, L["silence"]), (1.0, 4.0, L["participant"]),
           (4.0, 5.0, L["silence"]), (5.0, 10.0, L["participant"])])


def test_overlap_label(L):
    check("overlap_crosstalk_region",
          timeline(10.0, [(2, 9)], [(2, 6)], [(5, 9)], True, L),
          [(0.0, 2.0, L["silence"]), (2.0, 5.0, L["participant"]),
           (5.0, 6.0, L["overlap"]), (6.0, 9.0, L["interviewer"]),
           (9.0, 10.0, L["silence"])])

    check("overlap_fully_contained",
          timeline(8.0, [(3, 5)], [(1, 7)], [(2, 6)], True, L),
          [(0.0, 3.0, L["silence"]), (3.0, 5.0, L["overlap"]),
           (5.0, 8.0, L["silence"])])

    check("overlap_impossible_in_train",
          timeline(8.0, [(3, 5)], [(1, 7)], [(2, 6)], False, L),
          [(0.0, 3.0, L["silence"]), (3.0, 5.0, L["participant"]),
           (5.0, 8.0, L["silence"])])


def test_missing_segmentation(L):
    check("missing_segmentation_all_par",
          timeline(6.0, [(1, 3), (4, 6)], [], [], False, L,
                   segmentation_missing=True),
          [(0.0, 1.0, L["silence"]), (1.0, 3.0, L["participant"]),
           (3.0, 4.0, L["silence"]), (4.0, 6.0, L["participant"])])

    rows = si.build_timeline(6.0, [(1, 3)], [], [], False, L, TOL,
                             segmentation_missing=True)
    par = [r for r in rows if r["label"] == L["participant"]]
    check("missing_segmentation_source_is_assumption",
          [r["source"] for r in par], [si.SRC_ASSUMED_PAR])


def test_train_source_provenance(L):
    rows = si.build_timeline(8.0, [(1, 2), (6, 8)], [(1, 2)], [], False, L, TOL)
    check("train_par_source",
          [r["source"] for r in rows if r["label"] == L["participant"]],
          [si.SRC_ANNOTATION])
    check("train_int_source_is_assumption",
          [r["source"] for r in rows if r["label"] == L["interviewer"]],
          [si.SRC_TRAIN_ASSUMPTION])


def test_annotation_past_audio_end(L):
    check("annotation_clipped_to_audio",
          timeline(5.0, [(1, 5)], [(1, 9)], [], False, L),
          [(0.0, 1.0, L["silence"]), (1.0, 5.0, L["participant"])])

    check("vad_clipped_to_audio",
          timeline(5.0, [(1, 7)], [(1, 7)], [], False, L),
          [(0.0, 1.0, L["silence"]), (1.0, 5.0, L["participant"])])


def test_merge_behaviour(L):
    check("merge_adjacent_same_label",
          timeline(6.0, [(1, 5)], [(1, 3), (3, 5)], [], False, L),
          [(0.0, 1.0, L["silence"]), (1.0, 5.0, L["participant"]),
           (5.0, 6.0, L["silence"])])

    check("no_merge_across_labels",
          timeline(6.0, [(1, 5)], [(1, 3)], [(3, 5)], True, L),
          [(0.0, 1.0, L["silence"]), (1.0, 3.0, L["participant"]),
           (3.0, 5.0, L["interviewer"]), (5.0, 6.0, L["silence"])])

    rows = si.merge_adjacent([
        {"start_time": 0.0, "end_time": 1.0, "label": L["participant"],
         "vad_state": si.VAD_POS, "source": si.SRC_ANNOTATION, "reason": ""},
        {"start_time": 1.0, "end_time": 2.0, "label": L["participant"],
         "vad_state": si.VAD_POS, "source": si.SRC_ASSUMED_PAR, "reason": ""},
    ], TOL)
    check("no_merge_across_sources", len(rows), 2)


def test_primitives():
    check("overlap_disjoint", si.overlap(0, 1, 2, 3), 0.0)
    check("overlap_partial", si.overlap(0, 2, 1, 3), 1.0)
    check("overlap_contained", si.overlap(1, 2, 0, 5), 1.0)
    check("total_overlap_sums", si.total_overlap(0, 10, [(1, 2), (4, 6)]), 3.0)

    check("merge_touching", si.merge_intervals([(0, 1), (1, 2)]), [(0.0, 2.0)])
    check("merge_overlapping", si.merge_intervals([(0, 2), (1, 3)]), [(0.0, 3.0)])
    check("merge_unsorted", si.merge_intervals([(5, 6), (0, 1)]),
          [(0.0, 1.0), (5.0, 6.0)])
    check("merge_drops_empty", si.merge_intervals([(1, 1), (2, 3)]), [(2.0, 3.0)])
    check("merge_within_tolerance",
          si.merge_intervals([(0, 1), (1.0005, 2)], TOL), [(0.0, 2.0)])

    check("complement_middle", si.complement([(2, 5)], 0, 10),
          [(0.0, 2.0), (5.0, 10.0)])
    check("complement_full", si.complement([(0, 10)], 0, 10), [])
    check("complement_empty", si.complement([], 0, 10), [(0.0, 10.0)])
    check("complement_edges", si.complement([(0, 2), (8, 10)], 0, 10),
          [(2.0, 8.0)])
    check("complement_ignores_sliver",
          si.complement([(0, 5), (5.0005, 10)], 0, 10, TOL), [])

    check("clip_to_range", si.clip_intervals([(-1, 2), (9, 12)], 0, 10),
          [(0.0, 2.0), (9.0, 10.0)])
    check("clip_drops_outside", si.clip_intervals([(20, 30)], 0, 10), [])

    check("split_at_inner_boundary", si.split_at_boundaries(0, 10, [3, 7]),
          [(0.0, 3.0), (3.0, 7.0), (7.0, 10.0)])
    check("split_ignores_outer", si.split_at_boundaries(0, 10, [-5, 15]),
          [(0.0, 10.0)])
    check("split_ignores_own_edges", si.split_at_boundaries(0, 10, [0, 10]),
          [(0.0, 10.0)])
    check("boundaries_collected",
          si.annotation_boundaries([(1, 2)], [(2, 3)]), [1.0, 2.0, 3.0])


def test_validation(L):
    good = si.build_timeline(10.0, [(2, 5)], [(2, 5)], [], False, L, TOL)
    check("validate_accepts_good",
          si.validate_timeline(good, 10.0, L, TOL), [])

    def checks_for(rows, duration=10.0):
        return sorted({c for c, _ in
                       si.validate_timeline(rows, duration, L, TOL)})

    def row(s, e, label, vad=si.VAD_POS, source=si.SRC_ANNOTATION):
        return {"start_time": s, "end_time": e, "label": label,
                "vad_state": vad, "source": source, "reason": ""}

    check("validate_empty", checks_for([]), ["empty_timeline"])

    check("validate_detects_gap",
          "gap" in checks_for([row(0, 4, L["participant"]),
                               row(6, 10, L["participant"])]), True)

    check("validate_detects_overlap",
          "overlap" in checks_for([row(0, 6, L["participant"]),
                                   row(4, 10, L["participant"])]), True)

    check("validate_detects_bad_label",
          "bad_label" in checks_for([row(0, 10, "PAT")]), True)

    check("validate_detects_vad_mismatch",
          "vad_label_mismatch" in checks_for(
              [row(0, 10, L["silence"], vad=si.VAD_POS)]), True)

    check("validate_detects_end_past_audio",
          "end_past_audio" in checks_for([row(0, 12, L["participant"])]), True)

    check("validate_detects_short_coverage",
          "coverage_end" in checks_for([row(0, 8, L["participant"])]), True)

    check("validate_detects_late_start",
          "coverage_start" in checks_for([row(2, 10, L["participant"])]), True)

    check("validate_detects_non_positive_duration",
          "non_positive_duration" in checks_for([row(0, 0, L["participant"]),
                                                 row(0, 10, L["participant"])]),
          True)

    check("validate_accepts_mixed_labels",
          checks_for([row(0, 2, L["silence"], vad=si.VAD_NEG, source=si.SRC_VAD),
                      row(2, 4, L["participant"]),
                      row(4, 6, L["overlap"]),
                      row(6, 8, L["interviewer"]),
                      row(8, 10, L["error"], source=si.SRC_ERR)]),
          [])


def main():
    config = sys.argv[1] if len(sys.argv) > 1 else "config/step1_vad.yaml"
    cfg_path = Path(config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    with open(cfg_path) as f:
        L = yaml.safe_load(f)["annotation"]["output_labels"]

    for key in ("silence", "participant", "interviewer", "overlap", "error"):
        if key not in L:
            raise KeyError(f"config annotation.output_labels is missing '{key}'")

    test_spec_cases(L)
    test_overlap_label(L)
    test_missing_segmentation(L)
    test_train_source_provenance(L)
    test_annotation_past_audio_end(L)
    test_merge_behaviour(L)
    test_primitives()
    test_validation(L)

    for name, got, want in FAILED:
        print(f"FAIL {name}\n     got  {got}\n     want {want}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed "
          f"(labels from {cfg_path.name}: "
          f"{'/'.join(L[k] for k in ('silence', 'participant', 'interviewer', 'overlap', 'error'))})")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
