"""Shared pupil preprocessing, used by the ds003838, Tobii-format and webcam pipelines.

Steps: mark invalid samples, widen each invalid stretch, fill short gaps, low-pass filter,
subtract the baseline, and reject trials whose baseline is unrealistically small.

Sources:
  Kret & Sjak-Shie (2019), Behavior Research Methods 51(3), 1336-1342,
    doi:10.3758/s13428-018-1075-y
  Mathot et al. (2018), Behavior Research Methods 50(1), 94-106,
    doi:10.3758/s13428-017-1007-2
"""

from dataclasses import dataclass

import numpy as np

from pupilad.signal import interpolate_short_gaps, lowpass_ignoring_nan, pad_mask

# Feasible pupil diameter, 1.5-9 mm (Kret & Sjak-Shie, 2019).
MIN_DIAMETER_MM = 1.5
MAX_DIAMETER_MM = 9.0
# Samples this close to an invalid stretch are dropped too. Kret & Sjak-Shie (2019) suggest 50 ms
# and say it depends on the tracker. 100 ms is this project's choice (ELN Table 1 compares both).
ARTIFACT_PAD_S = 0.1
# Longest gap that is filled in. This is the ELN limit. Kret & Sjak-Shie (2019) used 250 ms in
# their example, so 500 ms is the more permissive choice.
MAX_INTERPOLATED_GAP_S = 0.5
# Zero-phase low-pass at 4 Hz (Kret & Sjak-Shie, 2019, after Jackson & Sirois, 2009).
LOWPASS_CUTOFF_HZ = 4.0
# Engineering choices, not from a paper: the fewest valid samples worth filtering, and the share
# of a baseline window that must be valid.
MIN_VALID_SAMPLES = 100
MIN_BASELINE_VALID_FRACTION = 0.5


@dataclass
class CleanSignal:
    times: np.ndarray
    values: np.ndarray
    invalid: np.ndarray
    valid_fraction: float


def clean_signal(times, values, invalid, sample_rate_hz, pad_s=ARTIFACT_PAD_S):
    """Clean one recording onto a uniform grid. Times are in seconds and must be increasing.

    `values` can be mm or pixels. `CleanSignal.invalid` is the share of invalid input at each grid
    point, before gaps were filled, so it can be used to measure recording quality.
    """
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    invalid = pad_mask(times, np.asarray(invalid, dtype=bool) | ~np.isfinite(values), pad_s)
    grid = np.arange(times[0], times[-1], 1 / sample_rate_hz)
    if (~invalid).sum() < MIN_VALID_SAMPLES:
        return CleanSignal(grid, np.full(len(grid), np.nan), np.ones(len(grid)), 0.0)
    resampled = interpolate_short_gaps(times, values, invalid, grid, MAX_INTERPOLATED_GAP_S)
    filtered = lowpass_ignoring_nan(resampled, sample_rate_hz, LOWPASS_CUTOFF_HZ)
    return CleanSignal(
        grid, filtered, np.interp(grid, times, invalid.astype(float)), float(1 - invalid.mean())
    )


def values_at(signal, times):
    """Cleaned value at the nearest grid point to each time, or NaN outside the recording."""
    times = np.asarray(times, dtype=float)
    if len(signal.times) < 2:
        return np.full(len(times), np.nan)
    step = signal.times[1] - signal.times[0]
    index = np.rint((times - signal.times[0]) / step).astype(int)
    # The grid stops just before the last sample, so allow one step past its end.
    inside = (index >= 0) & (index <= len(signal.times))
    index = np.clip(index, 0, len(signal.times) - 1)
    return np.where(inside, signal.values[index], np.nan)


def baseline_mean(values, min_baseline=None):
    """Mean of a baseline window, or NaN if the window is mostly missing or the mean is too small.

    Mathot et al. (2018) advise removing trials with an unrealistically small baseline. They advise
    choosing the minimum by eye from a histogram of each dataset's baselines and advise against a
    fixed rule such as 2.5 SD, so there is no default: pass the minimum chosen for that dataset.
    """
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if len(values) == 0 or valid.mean() < MIN_BASELINE_VALID_FRACTION:
        return np.nan
    baseline = float(values[valid].mean())
    return np.nan if baseline_too_small(baseline, min_baseline) else baseline


def baseline_too_small(baseline, min_baseline):
    return min_baseline is not None and baseline < min_baseline


def subtract_baseline(values, baseline):
    """Subtractive correction, which Mathot et al. (2018) recommend over dividing."""
    return np.asarray(values, dtype=float) - baseline
