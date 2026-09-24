#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import apply_controls_on, random_orthogonal_directions  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        fails.append(name)


def main():
    rng = np.random.default_rng(1234)
    dim, n_draws, tol = 64, 20, 1e-6

    u = rng.standard_normal(dim)
    u = u / np.linalg.norm(u)

    print("[A] shape, norm, orthogonality")
    U = random_orthogonal_directions(n_draws, u, 42, "FULL", 0, "cond_A", tol=tol)
    check("returns (n_draws, dim)", U.shape == (n_draws, dim), f"{U.shape}")
    check("dtype/device match a plain numpy array (float64)", U.dtype == np.float64)
    norms = np.linalg.norm(U, axis=1)
    check("every row has unit norm", np.allclose(norms, 1.0, atol=1e-9),
          f"max |1 - norm| = {np.abs(norms - 1.0).max():.3e}")
    cos = np.abs(U @ u)
    check("every row is orthogonal to u within tol", cos.max() < tol,
          f"max |u_rand . u| = {cos.max():.3e}, tol = {tol:.3e}")

    print("\n[B] steering magnitude is norm-matched (not recalibrated)")
    s = 3.0
    for i in (0, n_draws - 1):
        norm_rand = np.linalg.norm(s * U[i])
        check(f"||s * u_rand[{i}]|| == s", abs(norm_rand - s) < 1e-9,
              f"{norm_rand:.6f} vs {s:.6f}")
    norm_true = np.linalg.norm(s * u)
    check("||s * u_true|| == s", abs(norm_true - s) < 1e-9, f"{norm_true:.6f} vs {s:.6f}")

    print("\n[C] draws are distinct from each other")
    cross = np.abs(U @ U.T)
    np.fill_diagonal(cross, 0.0)
    check("no two of the n_draws rows are (near-)identical", cross.max() < 1 - 1e-6,
          f"max |u_i . u_j| (i!=j) = {cross.max():.6f}")

    print("\n[D] reproducibility -- same seed/parts -> bit-identical output")
    U2 = random_orthogonal_directions(n_draws, u, 42, "FULL", 0, "cond_A", tol=tol)
    check("rerunning with identical inputs reproduces U exactly",
          np.array_equal(U, U2))
    U3 = random_orthogonal_directions(n_draws, u, 42, "FULL", 1, "cond_A", tol=tol)
    check("a different fold produces a different draw (seed derives from *parts)",
          not np.array_equal(U, U3))

    print("\n[E] a near-degenerate case: n_draws=1, low dimension")
    u_lo = np.array([1.0, 0.0, 0.0])
    U_lo = random_orthogonal_directions(1, u_lo, 7, "PAT", 2, "cond_B", tol=tol)
    check("dim=3 still returns a valid unit orthogonal vector",
          abs(np.linalg.norm(U_lo[0]) - 1.0) < 1e-9
          and abs(U_lo[0] @ u_lo) < tol)

    print("\n[F] apply_controls_on() disables random_orthogonal alongside the "
          "other two controls when controls_on is false")
    cfg = {"controls": {
        "controls_on": False,
        "random_direction": {"enabled": True},
        "shuffled_nuisance": {"enabled": True},
        "random_orthogonal": {"enabled": True},
    }}
    apply_controls_on(cfg)
    ctrl = cfg["controls"]
    check("random_direction forced to disabled", ctrl["random_direction"]["enabled"] is False)
    check("shuffled_nuisance forced to disabled", ctrl["shuffled_nuisance"]["enabled"] is False)
    check("random_orthogonal forced to disabled", ctrl["random_orthogonal"]["enabled"] is False)

    print("\n[G] apply_controls_on() tolerates a config that has no "
          "random_orthogonal block at all (older/other configs)")
    cfg2 = {"controls": {
        "controls_on": False,
        "random_direction": {"enabled": True},
        "shuffled_nuisance": {"enabled": True},
    }}
    try:
        apply_controls_on(cfg2)
        check("no crash when random_orthogonal is absent from controls", True)
    except Exception as e:  # noqa: BLE001
        check("no crash when random_orthogonal is absent from controls", False, repr(e))

    print(f"\n{'-' * 70}")
    if fails:
        print(f"FAILED: {len(fails)} check(s): {fails}")
        return 1
    print("ALL CHECKS PASSED -- random_orthogonal_directions() is unit-norm, exactly "
          "orthogonal to u, norm-matched under the true s_k, reproducible, distinct "
          "across draws, and apply_controls_on() gates it correctly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
