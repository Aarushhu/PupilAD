"""The 12 pupil features computed for each task, shared by every data source.

Eleven features come from a single trial. The twelfth, task-load slope, needs several trials at
different loads, so it is computed for each person and condition in `task_features`.

Input is a cleaned trace (blinks removed, gaps up to 500 ms filled, 4 Hz low-pass). Time is in
seconds from trial onset and diameter is in mm. "Dilation" is diameter minus the mean of the
pre-trial baseline (subtractive correction; Mathot et al., 2018).

Feature                Definition                                                       Unit
baseline_mm            mean diameter before trial onset                                 mm
peak_dilation_mm       highest dilation in the task window                              mm
latency_to_peak_s      time from trial onset to that peak                               s
recovery_slope_mm_s    slope of dilation in the recovery window after the task          mm/s
load_slope_mm          slope of end-of-task dilation across loads                       mm/load
cv                     SD / mean of diameter in the task window                         -
auc_mm_s               mean dilation times the length of the task window                mm s
drift_mm_s             slope of dilation across the whole task window                   mm/s
rise_time_s            time to go from 10% to 90% of the peak                           s
trough_mm              lowest dilation in the task window                               mm
asymmetry              mean of (left - right) / average of the two eyes                 -
valid_ratio            share of samples that were originally valid                      -

There are no velocity features, because webcams record at about 30 frames per second. The two
slopes are straight-line fits over 2 s or more, not sample-to-sample velocity.
"""

import numpy as np
import pandas as pd

from pupilad.signal import linear_slope

TRIAL_FEATURES = (
    "baseline_mm",
    "peak_dilation_mm",
    "latency_to_peak_s",
    "recovery_slope_mm_s",
    "cv",
    "auc_mm_s",
    "drift_mm_s",
    "rise_time_s",
    "trough_mm",
    "asymmetry",
    "valid_ratio",
)
LOAD_FEATURE = "load_slope_mm"
PUPIL_FEATURES = (*TRIAL_FEATURES[:4], LOAD_FEATURE, *TRIAL_FEATURES[4:])
# Not one of the 12: kept because the load slope is fitted to it.
END_DILATION = "end_dilation_mm"

# Engineering choice, not from a paper: a window with fewer valid samples than this gives NaN.
MIN_WINDOW_VALID_FRACTION = 0.5
# The usual 10-90% definition of rise time for a step-like signal (IEEE Std 181).
RISE_START_FRACTION = 0.1
RISE_END_FRACTION = 0.9
# A slope needs at least this many different loads.
MIN_LOADS = 2


def usable(values):
    return len(values) > 0 and np.isfinite(values).mean() >= MIN_WINDOW_VALID_FRACTION


def slope_ignoring_nan(times, values):
    if not usable(values):
        return np.nan
    valid = np.isfinite(values)
    return linear_slope(times[valid], values[valid])


def rise_time(times, dilation):
    """Time from the last point at or below 10% of the peak to the first at or above 90%."""
    valid = np.isfinite(dilation)
    times, dilation = times[valid], dilation[valid]
    peak_index = int(np.argmax(dilation))
    peak = dilation[peak_index]
    if peak <= 0:
        return np.nan
    low = np.flatnonzero(dilation[: peak_index + 1] <= RISE_START_FRACTION * peak)
    if len(low) == 0:
        return np.nan
    start = low[-1]
    high = np.flatnonzero(dilation[start : peak_index + 1] >= RISE_END_FRACTION * peak)
    return float(times[start + high[0]] - times[start])


def eye_asymmetry(left_mm, right_mm):
    """Positive when the left pupil is larger. Uses only samples where both eyes are valid."""
    left_mm, right_mm = np.asarray(left_mm, dtype=float), np.asarray(right_mm, dtype=float)
    difference = (left_mm - right_mm) / ((left_mm + right_mm) / 2)
    return float(np.nanmean(difference)) if usable(difference) else np.nan


def trial_features(
    times, diameter_mm, task_end_s, recovery_s, end_window_s, valid_ratio, asymmetry=np.nan
):
    """Features of one trial. Times below 0 are the baseline; the task runs from 0 to task_end_s."""
    # Rounded to 1 microsecond so a sample exactly on a window edge is not put on the wrong side.
    times = np.round(np.asarray(times, dtype=float), 6)
    diameter_mm = np.asarray(diameter_mm, dtype=float)
    features = dict.fromkeys((*TRIAL_FEATURES, END_DILATION), np.nan)
    features["valid_ratio"] = float(valid_ratio)
    features["asymmetry"] = float(asymmetry)

    before = diameter_mm[times < 0]
    if not np.isfinite(before).any():
        return features
    baseline = float(np.nanmean(before))
    features["baseline_mm"] = baseline
    dilation = diameter_mm - baseline

    in_recovery = (times >= task_end_s) & (times < task_end_s + recovery_s)
    features["recovery_slope_mm_s"] = slope_ignoring_nan(times[in_recovery], dilation[in_recovery])

    in_task = (times >= 0) & (times < task_end_s)
    task_times, task_dilation = times[in_task], dilation[in_task]
    if not usable(task_dilation):
        return features
    in_end = task_times >= task_end_s - end_window_s
    if np.isfinite(task_dilation[in_end]).any():
        features[END_DILATION] = float(np.nanmean(task_dilation[in_end]))
    features["peak_dilation_mm"] = float(np.nanmax(task_dilation))
    features["latency_to_peak_s"] = float(task_times[np.nanargmax(task_dilation)])
    features["trough_mm"] = float(np.nanmin(task_dilation))
    features["cv"] = float(np.nanstd(diameter_mm[in_task]) / np.nanmean(diameter_mm[in_task]))
    # Mean times duration, so that missing samples are not counted as zero dilation.
    features["auc_mm_s"] = float(np.nanmean(task_dilation) * task_end_s)
    features["drift_mm_s"] = slope_ignoring_nan(task_times, task_dilation)
    features["rise_time_s"] = rise_time(task_times, task_dilation)
    return features


def load_slope(trials):
    """Least-squares slope of mean end-of-task dilation across loads, each load weighted equally."""
    means = trials.groupby("load")[END_DILATION].mean().dropna()
    if len(means) < MIN_LOADS:
        return np.nan
    return linear_slope(means.index.to_numpy(dtype=float), means.to_numpy())


def task_features(trials, keys=("subject", "condition")):
    """All 12 features for each group in `keys`.

    The trial features are averaged within each load first, so a load with more surviving trials
    does not count for more.
    """
    rows = []
    for key, group in trials.groupby(list(keys)):
        means = group.groupby("load")[list(TRIAL_FEATURES)].mean().mean()
        rows.append(
            {
                **dict(zip(keys, key)),
                "n_trials": len(group),
                **means.to_dict(),
                LOAD_FEATURE: load_slope(group),
            }
        )
    return pd.DataFrame(rows)[[*keys, "n_trials", *PUPIL_FEATURES]]
