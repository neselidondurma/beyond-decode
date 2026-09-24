#!/usr/bin/env python3
import argparse
import ast
import csv
import logging
from pathlib import Path

import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
ADR = REPO_ROOT / "data/Adresso"
TRAIN = ADR / "train_split"
TEST = ADR / "test_split"

TRAIN_LABELS = TRAIN / "adresso-train-mmse-scores_orig.csv"
SPEAKER_DATA = TRAIN / "speaker_data.csv"
TEST_TASK1 = TEST / "task1.csv"
TEST_TASK2 = TEST / "task2.csv"

TEST_SEG = TEST / "segmentation"
TRAIN_SEG_OUT = TRAIN / "segmentation"
TEST_LABELS_OUT = TEST / "adresso-test-mmse-scores.csv"
SEGMENTS_LONG = ADR / "segments.csv"
SEG_SUMMARY = ADR / "segmentation_summary.csv"
REVIEW_QUEUE = ADR / "manual_review_flags.csv"

DX_MAP = {"Control": "cn", "ProbableAD": "ad"}

MIN_INV_MS = 100

CLIP_MS = 500
LOW_PAR_FRAC = 0.50
WIDE_GAP_S = 10.0

LOG = logging.getLogger("harmonise_adresso")


def duration_ms(wav):
    info = sf.info(str(wav))
    return info.frames / info.samplerate * 1000.0


def harmonise_test_labels(dry_run):
    dx = pd.read_csv(TEST_TASK1)
    mmse = pd.read_csv(TEST_TASK2)
    lab = dx.merge(mmse, on="ID", validate="one_to_one")
    if len(lab) != len(dx):
        raise SystemExit(f"task1/task2 do not align: {len(dx)} vs {len(lab)}")

    unknown = set(lab["Dx"]) - set(DX_MAP)
    if unknown:
        raise SystemExit(f"unmapped Dx values: {sorted(unknown)}")

    lab = lab.rename(columns={"ID": "adressfname"}).sort_values("adressfname")
    lab["dx"] = lab["Dx"].map(DX_MAP)
    lab["mmse"] = lab["MMSE"].astype(int)

    if not dry_run:
        with open(TEST_LABELS_OUT, "w", newline="\n") as fh:
            fh.write('"","adressfname","mmse","dx"\n')
            for i, r in enumerate(lab.itertuples(), start=1):
                fh.write(f'"{i}","{r.adressfname}",{r.mmse},"{r.dx}"\n')
    LOG.info("test labels: %d rows (%s) -> %s", len(lab),
             lab["dx"].value_counts().to_dict(),
             TEST_LABELS_OUT.relative_to(REPO_ROOT))
    return lab


def par_intervals_to_turns(segments, dur_ms):
    stats = {"clipped_ms": 0, "overlap_ms": 0, "n_absorbed": 0, "n_dropped": 0}

    par = []
    for b, e in sorted((int(b), int(e)) for b, e in segments):
        b_c, e_c = max(0, b), min(int(round(dur_ms)), e)
        stats["clipped_ms"] += max(0, b_c - b) + max(0, e - e_c)
        if e_c <= b_c:
            stats["n_dropped"] += 1
            continue
        if par and b_c < par[-1][1]:
            stats["overlap_ms"] += par[-1][1] - b_c
            par[-1][1] = b_c
            if par[-1][1] <= par[-1][0]:
                par.pop()
                stats["n_dropped"] += 1
        par.append([b_c, e_c])

    if not par:
        return [], stats

    for prev, nxt in zip(par, par[1:]):
        if 0 < nxt[0] - prev[1] < MIN_INV_MS:
            prev[1] = nxt[0]
            stats["n_absorbed"] += 1
    if par[0][0] < MIN_INV_MS:
        stats["n_absorbed"] += par[0][0] > 0
        par[0][0] = 0

    turns = []
    cursor = 0
    for b, e in par:
        if b > cursor:
            turns.append(("INV", cursor, b))
        turns.append(("PAR", b, e))
        cursor = e
    end = int(round(dur_ms))
    if end - cursor >= MIN_INV_MS:
        turns.append(("INV", cursor, end))

    stats["lead_in_ms"] = turns[0][2] - turns[0][1] if turns[0][0] == "INV" else 0
    stats["tail_ms"] = turns[-1][2] - turns[-1][1] if turns[-1][0] == "INV" else 0
    return turns, stats


def write_seg_csv(path, turns):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        w.writerow(["", "speaker", "begin", "end"])
        for i, (spk, b, e) in enumerate(turns, start=1):
            w.writerow([i, spk, b, e])


def harmonise_train_segmentation(dry_run):
    sd = pd.read_csv(SPEAKER_DATA)
    if not dry_run:
        TRAIN_SEG_OUT.mkdir(parents=True, exist_ok=True)

    rows, long_rows = [], []
    for r in sd.itertuples():
        sid = r.speaker
        wav = TRAIN / f"{sid}.wav"
        dur = duration_ms(wav)
        segments = ast.literal_eval(r.segments)

        if not segments:
            rows.append({"split": "train", "sample": sid, "duration_s": round(dur / 1000, 2),
                         "wav": str(wav.relative_to(REPO_ROOT)),
                         "segmentation": None, "source": "none",
                         "n_turns": None, "n_par": None, "n_inv": None,
                         "par_s": None, "inv_s": None, "par_frac": None,
                         "lead_in_s": None, "tail_s": None,
                         "clipped_ms": None, "overlap_ms": None,
                         "n_absorbed_gaps": None, "n_dropped": None})
            continue

        turns, st = par_intervals_to_turns(segments, dur)
        out = TRAIN_SEG_OUT / f"{sid}.csv"
        if not dry_run:
            write_seg_csv(out, turns)

        par_s = sum(e - b for s, b, e in turns if s == "PAR") / 1000
        inv_s = sum(e - b for s, b, e in turns if s == "INV") / 1000
        rows.append({"split": "train", "sample": sid, "duration_s": round(dur / 1000, 2),
                     "wav": str(wav.relative_to(REPO_ROOT)),
                     "segmentation": str(out.relative_to(REPO_ROOT)),
                     "source": "adresso_shipped_par_only",
                     "n_turns": len(turns),
                     "n_par": sum(1 for s, _, _ in turns if s == "PAR"),
                     "n_inv": sum(1 for s, _, _ in turns if s == "INV"),
                     "par_s": round(par_s, 2), "inv_s": round(inv_s, 2),
                     "par_frac": round(par_s * 1000 / dur, 4),
                     "lead_in_s": round(st["lead_in_ms"] / 1000, 2),
                     "tail_s": round(st["tail_ms"] / 1000, 2),
                     "clipped_ms": st["clipped_ms"], "overlap_ms": st["overlap_ms"],
                     "n_absorbed_gaps": st["n_absorbed"], "n_dropped": st["n_dropped"]})
        long_rows += [{"split": "train", "sample": sid, "turn": i, "speaker": s,
                       "begin_ms": b, "end_ms": e, "dur_ms": e - b}
                      for i, (s, b, e) in enumerate(turns, start=1)]

    n_missing = sum(1 for r in rows if r["segmentation"] is None)
    LOG.info("train segmentation: %d written, %d without any shipped intervals (%s)",
             len(rows) - n_missing, n_missing,
             ", ".join(r["sample"] for r in rows if r["segmentation"] is None))
    return rows, long_rows


def index_test_segmentation():
    rows, long_rows = [], []
    for f in sorted(TEST_SEG.glob("*.csv")):
        sid = f.stem
        d = pd.read_csv(f)
        dur = duration_ms(TEST / f"{sid}.wav")
        par_s = sum(d.loc[d.speaker == "PAR", "end"] - d.loc[d.speaker == "PAR", "begin"]) / 1000
        inv_s = sum(d.loc[d.speaker == "INV", "end"] - d.loc[d.speaker == "INV", "begin"]) / 1000
        lead = int(d["begin"].iloc[0]) if d["speaker"].iloc[0] == "INV" else 0
        tail = dur - int(d["end"].iloc[-1])
        rows.append({"split": "test", "sample": sid, "duration_s": round(dur / 1000, 2),
                     "wav": str((TEST / f"{sid}.wav").relative_to(REPO_ROOT)),
                     "segmentation": str(f.relative_to(REPO_ROOT)),
                     "source": "adresso_shipped_par_inv",
                     "n_turns": len(d),
                     "n_par": int((d.speaker == "PAR").sum()),
                     "n_inv": int((d.speaker == "INV").sum()),
                     "par_s": round(par_s, 2), "inv_s": round(inv_s, 2),
                     "par_frac": round(par_s * 1000 / dur, 4),
                     "lead_in_s": round(lead / 1000, 2), "tail_s": round(tail / 1000, 2),
                     "clipped_ms": None, "overlap_ms": None,
                     "n_absorbed_gaps": None, "n_dropped": None})
        long_rows += [{"split": "test", "sample": sid, "turn": int(t.Index) + 1,
                       "speaker": t.speaker, "begin_ms": int(t.begin),
                       "end_ms": int(t.end), "dur_ms": int(t.end) - int(t.begin)}
                      for t in d.itertuples()]
    LOG.info("test segmentation: indexed %d shipped files", len(rows))
    return rows, long_rows


def flag_for_review(summary, long):
    te = summary[summary.split == "test"]
    lead_cut, tail_cut = te.lead_in_s.quantile(0.99), te.tail_s.quantile(0.99)

    inv = long[(long.split == "train") & (long.speaker == "INV")]
    widest = inv.loc[inv.groupby("sample").dur_ms.idxmax()].set_index("sample") \
        if len(inv) else pd.DataFrame(columns=["dur_ms", "begin_ms"])

    out = []
    for r in summary[summary.split == "train"].itertuples():
        why, at, prio = [], None, None

        if pd.isna(r.par_frac):
            why, prio, at = ["NO_TIMESTAMPS"], 1, 0.0
        else:
            gap_s = widest.dur_ms.get(r.sample, 0) / 1000
            gap_at = widest.begin_ms.get(r.sample, 0) / 1000
            if r.clipped_ms > CLIP_MS:
                why.append(f"INTERVALS_PAST_EOF({r.clipped_ms / 1000:.1f}s)")
                prio, at = 2, max(0.0, r.duration_s - 15)
            if r.par_frac < LOW_PAR_FRAC:
                why.append(f"LOW_PAR_COVER({r.par_frac:.2f})")
                prio, at = 2, 0.0
            if prio is None:
                if r.n_inv == 0:
                    why.append("NO_INV(participant-only?)")
                    prio, at = 3, 0.0
                if r.lead_in_s > lead_cut:
                    why.append(f"LONG_LEAD_IN({r.lead_in_s:.1f}s)")
                    prio, at = 3, 0.0
                if gap_s > WIDE_GAP_S:
                    why.append(f"WIDE_GAP({gap_s:.1f}s)")
                    prio, at = 3, gap_at
                if r.tail_s > tail_cut:
                    why.append(f"LONG_TAIL({r.tail_s:.1f}s)")
                    prio, at = 3, round(r.duration_s - r.tail_s, 2)
        if not why:
            continue
        out.append({"priority": prio, "sample": r.sample, "wav": r.wav,
                    "duration_s": r.duration_s, "listen_at_s": at,
                    "reasons": "; ".join(why), "par_frac": r.par_frac,
                    "n_inv": r.n_inv, "lead_in_s": r.lead_in_s,
                    "tail_s": r.tail_s, "verdict": "", "notes": ""})

    q = pd.DataFrame(out).sort_values(
        ["priority", "par_frac", "sample"], na_position="first")
    LOG.info("review queue: %d/%d train files flagged  (P1 %d unusable, "
             "P2 %d likely misaligned, P3 %d residue-INV to confirm)",
             len(q), int((summary.split == "train").sum()),
             *[int((q.priority == p).sum()) for p in (1, 2, 3)])
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written without touching disk")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    harmonise_test_labels(args.dry_run)
    tr_rows, tr_long = harmonise_train_segmentation(args.dry_run)
    te_rows, te_long = index_test_segmentation()

    summary = pd.DataFrame(tr_rows + te_rows)
    long = pd.DataFrame(tr_long + te_long)
    queue = flag_for_review(summary, long)
    if not args.dry_run:
        summary.to_csv(SEG_SUMMARY, index=False)
        long.to_csv(SEGMENTS_LONG, index=False)
        queue.to_csv(REVIEW_QUEUE, index=False)
    LOG.info("summary: %d rows -> %s", len(summary), SEG_SUMMARY.relative_to(REPO_ROOT))
    LOG.info("long:    %d turns -> %s", len(long), SEGMENTS_LONG.relative_to(REPO_ROOT))
    LOG.info("review:  %d rows -> %s", len(queue), REVIEW_QUEUE.relative_to(REPO_ROOT))

    got = summary.dropna(subset=["par_frac"])
    for split, g in got.groupby("split"):
        LOG.info("%-5s n=%3d  par_frac median %.3f  inv_s median %.2f  n_turns median %.0f",
                 split, len(g), g.par_frac.median(), g.inv_s.median(), g.n_turns.median())


if __name__ == "__main__":
    main()
