#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import load_config, resolve            # noqa: E402


def run_block(block, hidden):
    out = block(hidden, attention_mask=None)
    return out[0] if isinstance(out, (tuple, list)) else out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20260906)
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    st = cfg["steering"]
    k, readout = int(st["layer_k"]), int(st["readout_layer"])
    feat_cfg = load_config(resolve(cfg["input"]["features_config"]))
    hf_id = feat_cfg["model"]["hf_id"]
    sr = int(feat_cfg["audio"]["target_sample_rate_hz"])

    from transformers import AutoConfig, Wav2Vec2FeatureExtractor
    from transformers import HubertModel

    token_path = resolve(feat_cfg["model"]["token_path"])
    token = token_path.read_text().strip() if token_path.exists() else None

    print(f"[setup] {hf_id}")
    model = HubertModel.from_pretrained(hf_id, token=token).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        hf_id, token=token, do_normalize=bool(feat_cfg["audio"]["normalize_input"]))

    conf = AutoConfig.from_pretrained(hf_id, token=token)
    encoder_class = type(model.encoder).__name__
    n_blocks = len(model.encoder.layers)
    print(f"[model] encoder={encoder_class}  blocks={n_blocks}  "
          f"do_stable_layer_norm={conf.do_stable_layer_norm}")

    fails = []

    def check(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    rng = np.random.default_rng(args.seed)
    audio = rng.standard_normal(int(args.seconds * sr)).astype(np.float32) * 0.05
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    with torch.inference_mode():
        hidden = model(inputs["input_values"], output_hidden_states=True).hidden_states
    T, D = hidden[0].shape[1], hidden[0].shape[2]
    print(f"[forward] {len(hidden)} hidden states, T={T} frames, D={D}\n")

    print("[A] numbering")
    check("n_hidden_states == config", len(hidden) == int(st["n_hidden_states"]),
          f"{len(hidden)} vs {st['n_hidden_states']}")
    check("n_blocks == n_hidden_states - 1", n_blocks == len(hidden) - 1,
          f"{n_blocks} vs {len(hidden) - 1}")
    check("encoder is the stable-layer-norm variant",
          encoder_class == st["site"]["encoder_class_expected"],
          f"{encoder_class}")
    check(f"steering layer k={k} is upstream of readout {readout}", k < readout)
    check("readout layer is not the final-LN state",
          readout < n_blocks,
          f"{readout} < {n_blocks} (hidden_states[{n_blocks}] is the only LN'd state)")

    print("\n[B] replay identity -- encoder.layers[k:readout] on hidden_states[k]")
    with torch.inference_mode():
        h = hidden[k]
        for j in range(k, readout):
            h = run_block(model.encoder.layers[j], h)
    err = (h - hidden[readout]).abs().max().item()
    scale = hidden[readout].abs().max().item()
    check(f"layers[{k}:{readout}](hidden_states[{k}]) == hidden_states[{readout}]",
          err < 1e-4, f"max|diff| = {err:.3e}  (activation scale {scale:.3f})")

    print("\n[C] the off-by-one, for contrast")
    with torch.inference_mode():
        wrong = run_block(model.encoder.layers[k - 1], hidden[k])
    werr = (wrong - hidden[readout]).abs().max().item()
    check(f"layers[{k - 1}](hidden_states[{k}]) != hidden_states[{readout}]",
          werr > 1e-2, f"max|diff| = {werr:.3e} -- the wrong block is clearly wrong")
    with torch.inference_mode():
        prev = run_block(model.encoder.layers[k - 1], hidden[k - 1])
    perr = (prev - hidden[k]).abs().max().item()
    check(f"layers[{k - 1}](hidden_states[{k - 1}]) == hidden_states[{k}]",
          perr < 1e-4, f"max|diff| = {perr:.3e} -- confirms layers[j]: h[j] -> h[j+1]")

    print("\n[D] the encoder's final layer_norm")
    with torch.inference_mode():
        last = run_block(model.encoder.layers[n_blocks - 1], hidden[n_blocks - 1])
        normed = model.encoder.layer_norm(last)
    check(f"hidden_states[{n_blocks}] is layer_norm(block {n_blocks} output)",
          (normed - hidden[n_blocks]).abs().max().item() < 1e-4)
    check(f"hidden_states[{readout}] has NOT had the final layer_norm applied",
          (model.encoder.layer_norm(hidden[readout]) - hidden[readout])
          .abs().max().item() > 1e-2)

    print("\n[E] steering behaves as specified")
    grng = np.random.default_rng(args.seed + 1)
    u = grng.standard_normal(D)
    u = torch.tensor(u / np.linalg.norm(u), dtype=hidden[k].dtype)
    s, alpha = 3.0, 1.0
    with torch.inference_mode():
        steered = hidden[k] + alpha * s * u
        hs = steered
        for j in range(k, readout):
            hs = run_block(model.encoder.layers[j], hs)
    shift = ((steered - hidden[k]).mean(dim=1).squeeze(0) @ u).item()
    check("pooled layer-k projection shifts by exactly alpha * s",
          abs(shift - alpha * s) < 1e-3, f"{shift:.6f} vs {alpha * s:.6f}")
    check("alpha = 0 reproduces the baseline exactly",
          torch.equal(hidden[k] + 0.0 * s * u, hidden[k] + 0.0))
    dz = (hs.mean(dim=1) - hidden[readout].mean(dim=1)).norm().item()
    check("the perturbation actually reaches the readout layer", dz > 0,
          f"||pooled change at layer {readout}|| = {dz:.4f}")

    print(f"\n{'-' * 70}")
    if fails:
        print(f"FAILED: {len(fails)} check(s): {fails}")
        return 1
    print(f"ALL CHECKS PASSED -- steering at hidden_states[{k}] and replaying "
          f"encoder.layers[{k}:{readout}] lands exactly on hidden_states[{readout}].")
    return 0


if __name__ == "__main__":
    sys.exit(main())
