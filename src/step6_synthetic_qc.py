#!/usr/bin/env python3
import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import librosa  # noqa: E402
from srmrpy import srmr as srmr_metric  # noqa: E402

from src.data.qc.metrics import (  # noqa: E402
    load_qc_config,
    srmr_config,
    wada_snr,
)

QC_COLUMNS = [
    "participant_id", "partition", "condition", "distortion", "strength",
    "target_snr_db", "target_t60_sec", "measured_t60_sec",
    "full_path", "duration_sec", "n_samples", "peak", "rms",
    "wada_snr_db", "srmr", "status",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 6d FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def measure(path, sample_rate, srmr_cfg):
    x, sr = sf.read(str(path), dtype="float64", always_2d=False)
    if sr != sample_rate:
        raise ValueError(f"{path} is {sr} Hz, expected {sample_rate}")
    if x.ndim != 1:
        raise ValueError(f"{path} is not mono")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{path} contains non-finite samples")

    target_sr = int(srmr_cfg["resample_rate_hz"])
    x_srmr = librosa.resample(x, orig_sr=sr, target_sr=target_sr) if sr != target_sr else x
    srmr_value, _ = srmr_metric(x_srmr, target_sr,
                                fast=bool(srmr_cfg["fast"]), norm=bool(srmr_cfg["norm"]))
    return {
        "duration_sec": float(x.size) / float(sr),
        "n_samples": int(x.size),
        "peak": float(np.max(np.abs(x))) if x.size else 0.0,
        "rms": float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0,
        "wada_snr_db": float(wada_snr(x)),
        "srmr": float(srmr_value),
    }


def run(cfg, num_shards, shard):
    sample_rate = int(cfg["sample_rate_hz"])
    qc_cfg = load_qc_config(resolve(cfg["qc"]["qc_config"]))
    srmr_cfg = srmr_config(qc_cfg)

    manifest = pd.read_csv(resolve(cfg["outputs"]["audio_manifest_csv"]))
    if cfg["qc"]["streams"] != ["FULL"]:
        die(f"this step measures FULL only; config asks for {cfg['qc']['streams']}")

    work = manifest.sort_values(["participant_id", "condition"]).reset_index(drop=True)
    mine = work.iloc[shard::num_shards]
    print(f"STEP 6d -- shard {shard}/{num_shards}: {len(mine)} of {len(work)} recordings")
    print(f"  metrics         : wada_snr (src/data/qc/metrics.py), "
          f"srmr (srmrpy, fast={srmr_cfg['fast']}, norm={srmr_cfg['norm']}, "
          f"{srmr_cfg['resample_rate_hz']} Hz)")

    rows = []
    t0 = time.time()
    for n_done, row in enumerate(mine.to_dict("records"), start=1):
        record = {c: "NA" for c in QC_COLUMNS}
        record.update({
            "participant_id": row["participant_id"],
            "partition": row["partition"],
            "condition": row["condition"],
            "distortion": row["distortion"],
            "strength": row["strength"],
            "target_snr_db": row.get("target_snr_db", "NA"),
            "target_t60_sec": row.get("target_t60_sec", "NA"),
            "measured_t60_sec": row.get("measured_t60_sec", "NA"),
            "full_path": row["synthetic_full_path"],
        })
        try:
            record.update(measure(resolve(row["synthetic_full_path"]),
                                  sample_rate, srmr_cfg))
            record["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 -- recorded, never swallowed
            record["status"] = f"FAILED: {type(exc).__name__}: {exc}"
            print(f"  FAILED {row['participant_id']} {row['condition']}: {exc}",
                  flush=True)
        rows.append(record)

        if n_done % 25 == 0 or n_done == len(mine):
            rate = (time.time() - t0) / n_done
            print(f"  {n_done}/{len(mine)}  ({rate:.2f} s each, "
                  f"~{rate * (len(mine) - n_done) / 60:.1f} min left)", flush=True)

    out = resolve(cfg["outputs"]["shard_qc_pattern"].format(shard=shard))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=QC_COLUMNS).to_csv(out, index=False)

    n_failed = sum(1 for r in rows if not str(r["status"]).startswith("ok"))
    meta = {
        "step": "6d", "shard": shard,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_measured": len(rows), "n_failed": n_failed,
        "srmr_config": srmr_cfg,
        "wada_implementation": "src/data/qc/metrics.py:wada_snr",
        "elapsed_sec": round(time.time() - t0, 1),
        "device": "cpu",
    }
    with open(out.with_name(f"qc_metadata_shard{shard}.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"\n  wrote {len(rows)} rows ({n_failed} failed) -> {out}")

    if n_failed:
        die(f"shard {shard}: {n_failed} of {len(rows)} QC measurements failed. "
            f"See the status column of {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step6_synthetic.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        die(f"shard {args.shard} out of range for {args.num_shards} shards")
    cfg = load_config(resolve(args.config))
    cfg["_config_path"] = args.config
    run(cfg, args.num_shards, args.shard)


if __name__ == "__main__":
    main()
