#!/usr/bin/env python3

SRC_VAD = "pyannote"
SRC_ANNOTATION = "adresso_segmentation"
SRC_TRAIN_ASSUMPTION = "train_non_PAR_assumption"
SRC_ASSUMED_PAR = "missing_segmentation_assumed_par"
SRC_ERR = "unresolved_speaker"
SRC_MANUAL = "manual_segmentation_verified"

ERR_NO_OVERLAP = "no_speaker_overlap"
REASON_OVERLAP = "overlapping_speaker_annotation"

VAD_POS = "VAD+"
VAD_NEG = "VAD-"


def overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def total_overlap(start, end, intervals):
    return sum(overlap(start, end, s, e) for s, e in intervals)


def merge_intervals(intervals, tolerance=0.0):
    clean = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    merged = []
    for s, e in clean:
        if merged and s <= merged[-1][1] + tolerance:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [tuple(m) for m in merged]


def clip_intervals(intervals, start, end):
    out = []
    for s, e in intervals:
        s, e = max(float(s), start), min(float(e), end)
        if e > s:
            out.append((s, e))
    return out


def complement(intervals, start, end, tolerance=0.0):
    out, cursor = [], float(start)
    for s, e in intervals:
        if s - cursor > tolerance:
            out.append((cursor, s))
        cursor = max(cursor, e)
    if end - cursor > tolerance:
        out.append((cursor, float(end)))
    return out


def split_at_boundaries(start, end, boundaries, tolerance=0.0):
    cuts = sorted({float(b) for b in boundaries
                   if start + tolerance < float(b) < end - tolerance})
    edges = [float(start)] + cuts + [float(end)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)
            if edges[i + 1] - edges[i] > tolerance]


def annotation_boundaries(*interval_lists):
    return sorted({b for intervals in interval_lists
                   for s, e in intervals for b in (s, e)})


def assign_train_chunk(start, end, par, labels, tolerance=0.0,
                       segmentation_missing=False, manual_segmentation=False):
    if segmentation_missing:
        return labels["participant"], SRC_ASSUMED_PAR, ""
    if total_overlap(start, end, par) > tolerance:
        source = SRC_MANUAL if manual_segmentation else SRC_ANNOTATION
        return labels["participant"], source, ""
    return labels["interviewer"], SRC_TRAIN_ASSUMPTION, ""


def assign_test_chunk(start, end, par, inv, labels, tolerance=0.0,
                      manual_segmentation=False):
    par_ov = total_overlap(start, end, par)
    inv_ov = total_overlap(start, end, inv)
    if par_ov <= tolerance and inv_ov <= tolerance:
        return labels["error"], SRC_ERR, ERR_NO_OVERLAP
    if abs(par_ov - inv_ov) <= tolerance:
        return labels["overlap"], SRC_ANNOTATION, REASON_OVERLAP
    if par_ov > inv_ov:
        source = SRC_MANUAL if manual_segmentation else SRC_ANNOTATION
        return labels["participant"], source, ""
    return labels["interviewer"], SRC_ANNOTATION, ""


def merge_adjacent(rows, tolerance=0.0):
    out = []
    for r in rows:
        p = out[-1] if out else None
        if (p and r["label"] == p["label"] and r["vad_state"] == p["vad_state"]
                and r["source"] == p["source"] and r["reason"] == p["reason"]
                and abs(r["start_time"] - p["end_time"]) <= tolerance):
            p["end_time"] = r["end_time"]
        else:
            out.append(dict(r))
    return out


def build_timeline(duration, vad_positive, par, inv, has_interviewer_annotation,
                   labels, tolerance=0.0, segmentation_missing=False,
                   manual_segmentation=False):
    vad_pos = merge_intervals(clip_intervals(vad_positive, 0.0, duration), tolerance)
    par = merge_intervals(clip_intervals(par, 0.0, duration), tolerance)
    inv = merge_intervals(clip_intervals(inv, 0.0, duration), tolerance)

    rows = [{"start_time": s, "end_time": e, "label": labels["silence"],
             "vad_state": VAD_NEG, "source": SRC_VAD, "reason": ""}
            for s, e in complement(vad_pos, 0.0, duration, tolerance)]

    cuts = (annotation_boundaries(par, inv) if has_interviewer_annotation
            else annotation_boundaries(par))

    for vs, ve in vad_pos:
        for s, e in split_at_boundaries(vs, ve, cuts, tolerance):
            if has_interviewer_annotation:
                label, source, reason = assign_test_chunk(
                    s, e, par, inv, labels, tolerance, manual_segmentation)
            else:
                label, source, reason = assign_train_chunk(
                    s, e, par, labels, tolerance, segmentation_missing,
                    manual_segmentation)
            rows.append({"start_time": s, "end_time": e, "label": label,
                         "vad_state": VAD_POS, "source": source,
                         "reason": reason})

    rows.sort(key=lambda r: (r["start_time"], r["end_time"]))
    return merge_adjacent(rows, tolerance)


def validate_timeline(rows, duration, labels, tolerance=0.001,
                      minimum_chunk_duration=0.0):
    problems = []
    allowed = {labels["silence"], labels["participant"], labels["interviewer"],
               labels["overlap"], labels["error"]}
    speech = allowed - {labels["silence"]}

    if not rows:
        return [("empty_timeline", "no rows produced")]

    for i, r in enumerate(rows):
        if r["start_time"] < -tolerance:
            problems.append(("negative_start", f"row {i}: {r['start_time']}"))
        if r["end_time"] <= r["start_time"]:
            problems.append(("non_positive_duration",
                             f"row {i}: {r['start_time']}->{r['end_time']}"))
        if r["end_time"] > duration + tolerance:
            problems.append(("end_past_audio",
                             f"row {i}: {r['end_time']} > {duration}"))
        if r["label"] not in allowed:
            problems.append(("bad_label", f"row {i}: {r['label']!r}"))
        expected_vad = VAD_NEG if r["label"] == labels["silence"] else VAD_POS
        if r["label"] in allowed and r["vad_state"] != expected_vad:
            problems.append(("vad_label_mismatch",
                             f"row {i}: {r['label']} tagged {r['vad_state']}"))
        if (minimum_chunk_duration > 0
                and r["end_time"] - r["start_time"] < minimum_chunk_duration):
            problems.append(("below_minimum_chunk_duration",
                             f"row {i}: {r['end_time'] - r['start_time']:.6f}s"))

    for i in range(1, len(rows)):
        if rows[i]["start_time"] < rows[i - 1]["start_time"] - tolerance:
            problems.append(("unsorted", f"row {i} starts before row {i - 1}"))
        if rows[i]["start_time"] < rows[i - 1]["end_time"] - tolerance:
            problems.append(("overlap", f"rows {i - 1}/{i}: "
                                        f"{rows[i - 1]['end_time']} -> "
                                        f"{rows[i]['start_time']}"))
        if rows[i]["start_time"] > rows[i - 1]["end_time"] + tolerance:
            problems.append(("gap", f"rows {i - 1}/{i}: "
                                    f"{rows[i - 1]['end_time']} -> "
                                    f"{rows[i]['start_time']}"))

    if abs(rows[0]["start_time"]) > tolerance:
        problems.append(("coverage_start", f"starts at {rows[0]['start_time']}"))
    if abs(rows[-1]["end_time"] - duration) > tolerance:
        problems.append(("coverage_end",
                         f"ends at {rows[-1]['end_time']}, audio is {duration}"))

    covered = sum(r["end_time"] - r["start_time"] for r in rows)
    if abs(covered - duration) > max(tolerance, tolerance * len(rows)):
        problems.append(("duration_accounting",
                         f"chunks sum to {covered:.6f}, audio is {duration:.6f}"))

    sil = sum(r["end_time"] - r["start_time"] for r in rows
              if r["label"] == labels["silence"])
    spk = sum(r["end_time"] - r["start_time"] for r in rows
              if r["label"] in speech)
    if abs(sil + spk - duration) > max(tolerance, tolerance * len(rows)):
        problems.append(("sil_plus_vad_positive",
                         f"SIL {sil:.6f} + VAD+ {spk:.6f} != {duration:.6f}"))

    return problems
