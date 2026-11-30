import time
import numpy as np
from core.smoothing import smooth_pin_locked_curve
from core.fcurve_io import align_quaternion_signs


def rms_jerk(values: np.ndarray) -> float:
    """Third finite difference (m/frame^3 or rad/frame^3) RMS."""
    jerk = np.diff(values, n=3)
    return float(np.sqrt(np.mean(jerk ** 2)))


def make_shaky_curve(num_frames: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    frames = np.arange(num_frames, dtype=np.float64)
    base = np.sin(2.0 * np.pi * frames / 40.0)
    shaky = base + rng.normal(0.0, 0.06, size=num_frames)
    pinned = [0, 10, 30, 50, 70, 90, num_frames - 1]
    return frames, shaky, pinned


def test_shake_reduction_at_least_40_percent():
    frames, shaky, pinned = make_shaky_curve()
    raw_j = rms_jerk(shaky)
    cleaned = smooth_pin_locked_curve(frames, shaky, pinned, slider_alpha=1.0)
    clean_j = rms_jerk(cleaned)

    drop_pct = ((raw_j - clean_j) / raw_j) * 100.0
    assert drop_pct >= 40.0, f"Shake dropped {drop_pct:.2f}%, expected >= 40%"


def test_pinned_extreme_drift_within_0_001():
    frames, shaky, pinned = make_shaky_curve()
    cleaned = smooth_pin_locked_curve(frames, shaky, pinned, slider_alpha=1.0)

    max_drift = float(np.max(np.abs(cleaned[pinned] - shaky[pinned])))
    assert max_drift <= 0.001, f"Pinned pose drifted {max_drift:.6f} (limit: 0.001)"


def test_zero_360_degree_flips():
    quats = np.tile(np.array([0.9239, 0.3827, 0.0, 0.0]), (12, 1))
    quats[4] *= -1.0 
    quats[9] *= -1.0

    fixed = align_quaternion_signs(quats)
    dots = np.sum(fixed[:-1] * fixed[1:], axis=1)
    assert np.all(dots >= 0.0), f"Quaternion sign flip detected (min dot = {dots.min()})"


def test_savgol_and_cubicspline_edge_cases():
    frames = np.array([1.0, 2.0, 3.0, 4.0])
    values = np.array([0.0, 0.5, 0.2, 1.0])
    out = smooth_pin_locked_curve(frames, values, pinned_indices=[0], slider_alpha=1.0)
    assert len(out) == 4 and abs(out[0] - values[0]) <= 0.001

    restored = smooth_pin_locked_curve(frames, values, pinned_indices=[0, 3], slider_alpha=0.0)
    assert np.array_equal(restored, values)


def test_solver_speed_under_15_ms():
    frames, shaky, pinned = make_shaky_curve(num_frames=240)
    t0 = time.perf_counter()
    smooth_pin_locked_curve(frames, shaky, pinned, slider_alpha=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15.0, f"Solver took {elapsed_ms:.2f} ms (limit: 15 ms)"