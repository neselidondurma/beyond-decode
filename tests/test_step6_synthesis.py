#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import step6_synthesis as s6  # noqa: E402

PASSED, FAILED = [], []


def check(name, got, want):
    ok = (np.isclose(got, want, rtol=1e-6, atol=1e-9)
          if isinstance(want, (int, float)) and isinstance(got, (int, float))
          else got == want)
    if ok:
        PASSED.append(name)
    else:
        FAILED.append((name, got, want))


def rng_signal(n, seed, scale=1.0):
    return np.random.default_rng(seed).standard_normal(n) * scale


def test_snr_scaling():
    n = 16000
    x = rng_signal(n, 1, scale=1.0)
    noise = rng_signal(n, 2, scale=1.0)
    for target_db in (20.0, 10.0, 0.0, -5.0):
        alpha = s6.snr_alpha(x, noise, target_db)
        y = s6.apply_additive_noise(x, noise, alpha)
        achieved_db = 20.0 * np.log10(
            np.linalg.norm(x) / np.linalg.norm(y - x))
        check(f"snr_scaling_target_{target_db}dB", achieved_db, target_db)


def test_participant_specific_scaling():
    n = 16000
    noise = rng_signal(n, 99, scale=1.0)
    x_quiet = rng_signal(n, 10, scale=0.1)
    x_loud = rng_signal(n, 10, scale=2.0)
    target_db = 10.0

    alpha_quiet = s6.snr_alpha(x_quiet, noise, target_db)
    alpha_loud = s6.snr_alpha(x_loud, noise, target_db)
    check("participant_scaling_lambdas_differ", alpha_quiet != alpha_loud, True)

    y_quiet = s6.apply_additive_noise(x_quiet, noise, alpha_quiet)
    y_loud = s6.apply_additive_noise(x_loud, noise, alpha_loud)
    snr_quiet = 20.0 * np.log10(np.linalg.norm(x_quiet) / np.linalg.norm(y_quiet - x_quiet))
    snr_loud = 20.0 * np.log10(np.linalg.norm(x_loud) / np.linalg.norm(y_loud - x_loud))
    check("participant_scaling_achieved_snr_identical", snr_quiet, snr_loud)
    check("participant_scaling_achieved_snr_matches_target", snr_quiet, target_db)


def test_same_noise_identity_across_snrs():
    n = 16000
    x = rng_signal(n, 3, scale=1.0)
    noise = rng_signal(n, 4, scale=1.0)
    mixtures = {}
    for target_db in (20.0, 0.0, -5.0):
        alpha = s6.snr_alpha(x, noise, target_db)
        mixtures[target_db] = s6.apply_additive_noise(x, noise, alpha)

    residuals = {db: (y - x) for db, y in mixtures.items()}
    unit_noise = noise / np.linalg.norm(noise)
    for db, residual in residuals.items():
        projection = np.dot(residual, unit_noise) * unit_noise
        collinearity_error = np.max(np.abs(residual - projection))
        check(f"same_noise_identity_collinear_{db}dB",
              collinearity_error < 1e-8, True)

    check("same_noise_identity_gains_differ",
          len({round(float(np.linalg.norm(r)), 6) for r in residuals.values()}), 3)


def test_musan_screening_stats():
    sample_rate = 16000

    steady = np.tile([0.05, -0.05], sample_rate * 3).astype(np.float64)
    stats_steady = s6.musan_screening_stats(steady, sample_rate, window_sec=1.0)
    check("steady_noise_small_rms_db_spread", stats_steady["rms_db_spread"] < 0.5, True)
    check("steady_noise_clip_fraction_zero", stats_steady["clip_fraction"], 0.0)
    check("steady_noise_rms_dbfs_matches_amplitude",
          abs(stats_steady["rms_dbfs"] - 20.0 * np.log10(0.05)) < 1e-6, True)

    bursty = np.zeros(sample_rate * 5, dtype=np.float64)
    bursty[2 * sample_rate:3 * sample_rate] = 0.5
    stats_bursty = s6.musan_screening_stats(bursty, sample_rate, window_sec=1.0)
    check("bursty_noise_large_rms_db_spread", stats_bursty["rms_db_spread"] > 20.0, True)
    check("steady_spread_less_than_bursty_spread",
          stats_steady["rms_db_spread"] < stats_bursty["rms_db_spread"], True)

    clipped = np.array([0.1, 0.999, 1.0, -1.0, 0.2, 0.3], dtype=np.float64)
    stats_clipped = s6.musan_screening_stats(clipped, sample_rate, window_sec=1.0)
    check("clip_fraction_counts_at_and_over_threshold", stats_clipped["clip_fraction"],
          3.0 / 6.0)

    too_short = np.zeros(100, dtype=np.float64)
    stats_short = s6.musan_screening_stats(too_short, sample_rate, window_sec=1.0)
    check("too_short_for_one_window_is_nan", np.isnan(stats_short["rms_db_spread"]), True)

    check("peak_abs_is_max_abs_sample", stats_clipped["peak_abs"], 1.0)


def test_rir_t60_selection():
    candidates = [
        {"path": "r1.wav", "measured_t60_sec": 0.28},
        {"path": "r2.wav", "measured_t60_sec": 0.61},
        {"path": "r3.wav", "measured_t60_sec": 0.93},
        {"path": "r4.wav", "measured_t60_sec": float("nan")},
    ]
    for target, expected_path in ((0.3, "r1.wav"), (0.5, "r2.wav"),
                                  (0.7, "r2.wav"), (0.9, "r3.wav")):
        best = s6.select_nearest_t60_rir(candidates, target)
        check(f"rir_t60_nearest_{target}", best["path"], expected_path)

    try:
        s6.select_nearest_t60_rir([{"path": "x", "measured_t60_sec": float("nan")}], 0.5)
        check("rir_t60_all_nan_raises", "no exception", "ValueError")
    except ValueError:
        check("rir_t60_all_nan_raises", "ValueError", "ValueError")


def test_no_diagnosis_dependence():
    import inspect
    forbidden = {"label", "diagnosis", "dx", "mmse", "logit", "prediction",
                "probe", "classifier", "y_true", "target_label"}
    offenders = []
    for name, fn in inspect.getmembers(s6, inspect.isfunction):
        params = set(inspect.signature(fn).parameters)
        hit = params & forbidden
        if hit:
            offenders.append(f"{name}({hit})")
    check("no_function_takes_a_label_argument", offenders, [])


def test_output_duration_preserved():
    n = 16000
    x = rng_signal(n, 5, scale=1.0)

    noise = rng_signal(n, 6, scale=1.0)
    alpha = s6.snr_alpha(x, noise, 10.0)
    y_noise = s6.apply_additive_noise(x, noise, alpha)
    check("output_duration_additive_noise", y_noise.size, n)

    rir = np.zeros(200, dtype=np.float64)
    rir[5] = 1.0
    rir[50] = 0.3
    y_reverb = s6.apply_reverb(x, rir, direct_path_samples=5)
    check("output_duration_reverb", y_reverb.size, n)

    check("direct_path_index_is_largest_tap", s6.direct_path_index(rir), 5)


def test_no_source_mutation():
    x = np.array([0.1, 0.5, 1.5, -1.5, 0.2], dtype=np.float64)
    original = x.copy()
    y, peak, scale = s6.clip_guard(x, peak_limit=0.99)
    check("clip_guard_does_not_mutate_input", np.array_equal(x, original), True)
    check("clip_guard_scales_down_when_over_limit", scale < 1.0, True)
    check("clip_guard_result_within_limit", float(np.max(np.abs(y))) <= 0.99 + 1e-9, True)

    within_limits = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    y2, peak2, scale2 = s6.clip_guard(within_limits, peak_limit=0.99)
    check("clip_guard_noop_within_limit", scale2, 1.0)
    check("clip_guard_noop_returns_same_values", np.array_equal(y2, within_limits), True)


def test_existing_synthetic_regression():
    seq, seed_int = s6.participant_seed("adrso002", 42)
    seq2, seed_int2 = s6.participant_seed("adrso002", 42, salt=None)
    check("white_noise_seed_unaffected_by_salt_param", seed_int, seed_int2)

    noise = s6.make_noise(1000, seq, "gaussian_white")
    check("white_noise_unit_variance", abs(float(np.std(noise)) - 1.0) < 0.05, True)

    try:
        s6.make_noise(10, seq, "not_a_real_noise_type")
        check("unsupported_noise_type_raises", "no exception", "ValueError")
    except ValueError:
        check("unsupported_noise_type_raises", "ValueError", "ValueError")

    try:
        import pyroomacoustics  # noqa: F401
        has_pra = True
    except ImportError:
        has_pra = False

    if has_pra:
        info = s6.build_rir(
            target_t60_sec=0.3,
            dimensions=[6.0, 5.0, 3.0],
            source_position=[2.0, 2.4, 1.5],
            microphone_position=[2.36, 2.56, 1.42],
            sample_rate=16000,
            calibrate=True,
            bounds_sec=[0.05, 1.5],
            tolerance_sec=0.02,
            max_iterations=15,
            decay_db=60,
            secondary_decay_db=[],
        )
        check("rir_bisection_converges_near_target",
              abs(info["measured_t60_sec"] - 0.3) <= 0.02, True)
        check("rir_direct_path_is_largest_tap",
              info["direct_path_samples"], s6.direct_path_index(info["rir"]))
    else:
        PASSED.append("rir_bisection_skipped_no_pyroomacoustics")


def main():
    test_snr_scaling()
    test_participant_specific_scaling()
    test_same_noise_identity_across_snrs()
    test_musan_screening_stats()
    test_rir_t60_selection()
    test_no_diagnosis_dependence()
    test_output_duration_preserved()
    test_no_source_mutation()
    test_existing_synthetic_regression()

    for name, got, want in FAILED:
        print(f"FAIL {name}\n     got  {got}\n     want {want}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
