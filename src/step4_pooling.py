#!/usr/bin/env python3
import numpy as np

CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)

RECEPTIVE_FIELD_SAMPLES = 400

POOLING_VERSION = 1


WHISPER_MEL_HOP_SAMPLES = 160
WHISPER_MAX_MEL_FRAMES = 3000
WHISPER_ENCODER_DOWNSAMPLE = 2
WHISPER_MAX_ENCODER_FRAMES = WHISPER_MAX_MEL_FRAMES // WHISPER_ENCODER_DOWNSAMPLE


def n_whisper_encoder_frames(n_samples, hop=WHISPER_MEL_HOP_SAMPLES,
                              downsample=WHISPER_ENCODER_DOWNSAMPLE):
    mel = int(round(n_samples / hop))
    if mel <= 0:
        return 0
    frames = (mel - 1) // downsample + 1
    return min(frames, WHISPER_MAX_ENCODER_FRAMES)


def n_valid_frames(n_samples, family="wav2vec2_style"):
    if family == "whisper":
        return n_whisper_encoder_frames(n_samples)
    return n_hubert_frames(n_samples)


class OverlapNotSupported(RuntimeError):
    pass


def window_spans(n_samples, chunk_len, overlap=0):
    if overlap:
        raise OverlapNotSupported(
            "STOP -- overlap_seconds must be 0.0 in Step 4 (section 26 of "
            "mcp/step4.md). Overlapping windows would let the overlapped "
            "frames enter the pooling sums twice. Define how overlapped "
            "regions are prevented from receiving excess weight before "
            "enabling this."
        )
    if n_samples <= 0:
        return []
    if n_samples <= chunk_len:
        return [(0, n_samples)]
    spans = []
    start = 0
    while start < n_samples:
        spans.append((start, min(start + chunk_len, n_samples)))
        start += chunk_len
    return spans


def n_hubert_frames(n_samples, kernels=CONV_KERNELS, strides=CONV_STRIDES):
    length = int(n_samples)
    for kernel, stride in zip(kernels, strides):
        length = (length - kernel) // stride + 1
        if length <= 0:
            return 0
    return length


def can_yield_frames(n_samples, receptive_field=RECEPTIVE_FIELD_SAMPLES):
    return int(n_samples) >= receptive_field and n_hubert_frames(n_samples) > 0


class FrameAccumulator:

    def __init__(self, n_layers, hidden_dim, dtype=np.float64):
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.frame_sum = np.zeros((self.n_layers, self.hidden_dim), dtype=dtype)
        self.frame_count = 0
        self.n_windows = 0

    def add_window(self, layer_frame_sums, n_frames):
        arr = np.asarray(layer_frame_sums, dtype=self.frame_sum.dtype)
        if arr.shape != self.frame_sum.shape:
            raise ValueError(
                f"window sums have shape {arr.shape}, expected {self.frame_sum.shape}"
            )
        if n_frames <= 0:
            raise ValueError("a window contributing 0 frames must not be added")
        if not np.isfinite(arr).all():
            raise ValueError("non-finite values in window frame sums")
        self.frame_sum += arr
        self.frame_count += int(n_frames)
        self.n_windows += 1

    def add_window_mean(self, layer_means, n_frames):
        self.add_window(np.asarray(layer_means, dtype=self.frame_sum.dtype) * int(n_frames),
                        n_frames)

    @property
    def is_empty(self):
        return self.frame_count == 0

    def embeddings(self, dtype=np.float32):
        if self.frame_count == 0:
            raise ValueError(
                "no frames accumulated -- a participant with no usable audio must "
                "be reported as NO_VALID_CHUNKS, never given an invented embedding "
                ""
            )
        return (self.frame_sum / self.frame_count).astype(dtype)


def pooling_self_test(tolerance=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    n_layers, hidden_dim = 4, 8
    lengths = [17, 3, 40]
    frames = [rng.normal(size=(n_layers, t, hidden_dim)) for t in lengths]

    acc = FrameAccumulator(n_layers, hidden_dim)
    for h in frames:
        acc.add_window(h.sum(axis=1), h.shape[1])
    pooled = acc.embeddings(dtype=np.float64)

    concat = np.concatenate(frames, axis=1).mean(axis=1)
    equal_weight = np.mean([h.mean(axis=1) for h in frames], axis=0)

    checks = []

    err = float(np.max(np.abs(pooled - concat)))
    checks.append((
        "frame_weighted_equals_concat_then_mean",
        err <= tolerance,
        f"max|E - mean(cat(H1,H2,H3))| = {err:.3e} <= {tolerance:.0e}",
    ))

    gap = float(np.max(np.abs(pooled - equal_weight)))
    checks.append((
        "does_not_reduce_to_equal_chunk_average",
        gap > tolerance,
        f"max|E - mean(mu_1,mu_2,mu_3)| = {gap:.3e} > {tolerance:.0e} "
        f"for chunk lengths {lengths}",
    ))

    checks.append((
        "frame_count_is_total_frames",
        acc.frame_count == sum(lengths),
        f"frame_count = {acc.frame_count}, sum(T_c) = {sum(lengths)}",
    ))

    acc_rev = FrameAccumulator(n_layers, hidden_dim)
    for h in reversed(frames):
        acc_rev.add_window(h.sum(axis=1), h.shape[1])
    order_err = float(np.max(np.abs(pooled - acc_rev.embeddings(dtype=np.float64))))
    checks.append((
        "order_invariant",
        order_err <= tolerance,
        f"max|E_forward - E_reversed| = {order_err:.3e}",
    ))

    acc_mu = FrameAccumulator(n_layers, hidden_dim)
    for h in frames:
        acc_mu.add_window_mean(h.mean(axis=1), h.shape[1])
    mu_err = float(np.max(np.abs(pooled - acc_mu.embeddings(dtype=np.float64))))
    checks.append((
        "chunk_means_reweighted_match_frame_sums",
        mu_err <= tolerance,
        f"max|E_sums - E_means*T| = {mu_err:.3e}",
    ))

    sr, chunk_len = 16000, 20 * 16000
    short = window_spans(2 * sr, chunk_len)
    checks.append((
        "short_input_not_padded",
        short == [(0, 2 * sr)],
        f"2 s input -> {short} (one natural-length window, not 20 s)",
    ))

    long_spans = window_spans(45 * sr, chunk_len)
    expected = [(0, chunk_len), (chunk_len, 2 * chunk_len), (2 * chunk_len, 45 * sr)]
    covered = sum(e - s for s, e in long_spans)
    checks.append((
        "long_input_tail_window_is_short",
        long_spans == expected and covered == 45 * sr,
        f"45 s -> {[round((e - s) / sr, 1) for s, e in long_spans]} s, "
        f"covering {covered} of {45 * sr} samples exactly once",
    ))

    try:
        window_spans(45 * sr, chunk_len, overlap=sr)
        overlap_refused = False
    except OverlapNotSupported:
        overlap_refused = True
    checks.append((
        "nonzero_overlap_refused",
        overlap_refused,
        "window_spans raises OverlapNotSupported for overlap > 0 (section 26)",
    ))

    checks.append((
        "subframe_segment_yields_no_frames",
        n_hubert_frames(399) == 0 and n_hubert_frames(400) == 1
        and not can_yield_frames(399) and can_yield_frames(400),
        "399 samples -> 0 frames, 400 samples -> 1 frame",
    ))

    return all(ok for _, ok, _ in checks), checks


def main():
    passed, checks = pooling_self_test()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print(f"\nSTEP 4 POOLING SELF-TEST: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
