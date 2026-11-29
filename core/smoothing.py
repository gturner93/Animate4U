import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter


def smooth_pin_locked_curve(
    frames: np.ndarray,
    values: np.ndarray,
    pinned_indices: np.ndarray | list[int],
    slider_alpha: float = 1.0,
    window_length: int = 7,
    polyorder: int = 2,
) -> np.ndarray:
    """
    Smooth an F-curve using Savitzky-Golay filtering while locking pinned EXTREME
    keyframes to their exact original values via CubicSpline residual correction.
    """
    frames = np.asarray(frames, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n_keys = len(values)

    if n_keys < 3 or slider_alpha <= 0.0:
        return values.copy()

    alpha = float(np.clip(slider_alpha, 0.0, 1.0))

    eff_window = min(window_length, n_keys)
    if eff_window % 2 == 0:
        eff_window -= 1
    eff_window = max(eff_window, 3)

    eff_polyorder = 1 if eff_window == 3 else min(polyorder, eff_window - 1)

    smoothed = savgol_filter(values, window_length=eff_window, polyorder=eff_polyorder)

    pin_idx = np.unique(np.asarray(pinned_indices, dtype=int))
    pin_idx = pin_idx[(pin_idx >= 0) & (pin_idx < n_keys)]

    if len(pin_idx) == 1:
        correction = np.full(n_keys, values[pin_idx[0]] - smoothed[pin_idx[0]], dtype=np.float64)
        pin_locked = smoothed + correction
    elif len(pin_idx) >= 2:
        pin_frames = frames[pin_idx]
        residuals = values[pin_idx] - smoothed[pin_idx]

        spline = CubicSpline(pin_frames, residuals, bc_type="clamped")
        eval_frames = np.clip(frames, pin_frames[0], pin_frames[-1])
        pin_locked = smoothed + spline(eval_frames)
    else:
        pin_locked = smoothed

    return (1.0 - alpha) * values + alpha * pin_locked