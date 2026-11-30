import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter


def smooth_pin_locked_curve(
    frames: np.ndarray,
    values: np.ndarray,
    pinned_indices: list[int],
    slider_alpha: float = 1.0,
    window: int = 7,
    polyorder: int = 3,
) -> np.ndarray:
    n = len(values)
    if n < 3 or slider_alpha <= 0.0:
        return values.copy()

    win = min(window, n if n % 2 == 1 else n - 1)
    win = max(3, win)
    order = min(polyorder, win - 1)

    smoothed = savgol_filter(values, window_length=win, polyorder=order)

    if len(pinned_indices) == 1:
        idx = pinned_indices[0]
        smoothed = smoothed + (values[idx] - smoothed[idx])
    elif len(pinned_indices) >= 2:
        pin_frames = frames[pinned_indices]
        residuals = values[pinned_indices] - smoothed[pinned_indices]
        correction = CubicSpline(pin_frames, residuals, bc_type="natural")(frames)
        smoothed = smoothed + correction

    return (1.0 - slider_alpha) * values + slider_alpha * smoothed