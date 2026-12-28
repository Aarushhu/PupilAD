"""Ten pupil features that mean the same thing in a 2 s and a 26 s trial.

Rules: docs/analysis_plan_combined.md. The window is cut into five equal parts, and each feature is
standardised within each person, so units (mm or tracker units) and window length drop out.
"""

import numpy as np
import pandas as pd

from pupilad.preprocessing import MIN_BASELINE_VALID_FRACTION

N_PARTS = 5
FEATURES = (
    *(f"part_{i}" for i in range(1, N_PARTS + 1)),
    "peak",
    "trough",
    "peak_time_share",
    "spread",
    "slope",
)
MIN_WINDOW_VALID = 0.5  # engineering choice, same as the auditory oddball
MIN_SHARE_KEPT, MIN_PER_KIND = 0.5, 5  # same as the auditory and MCI oddball

MIN_NBACK_TRIALS = 100  # Robison & Garner's rule; their tracker loses the eyes often


def window_features(course):
    """Features of one baseline-corrected course that covers exactly the task window."""
    course = np.asarray(course, dtype=float)
    out = dict.fromkeys(FEATURES, np.nan)
    finite = np.isfinite(course)
    if len(course) < N_PARTS or finite.mean() < MIN_WINDOW_VALID:
        return out
    share = (np.arange(len(course)) + 0.5) / len(course)  # time as a share of the window
    part = np.minimum((share * N_PARTS).astype(int), N_PARTS - 1)
    for i in range(N_PARTS):
        here = finite & (part == i)
        if here.any():
            out[f"part_{i + 1}"] = float(course[here].mean())
    values, at = course[finite], share[finite]
    out["peak"], out["trough"] = float(values.max()), float(values.min())
    out["peak_time_share"] = float(at[np.argmax(values)])
    out["spread"] = float(values.std())
    centred = at - at.mean()
    out["slope"] = float((centred * values).sum() / (centred**2).sum())
    return out


def trial_course(signal, start_s, end_s, baseline_start_s, baseline_end_s):
    """Baseline-corrected course of one trial and whether enough of it was really recorded."""
    # Half a grid step of slack, so a sample on the edge isn't lost to rounding.
    step = signal.times[1] - signal.times[0]
    before = slice(*np.searchsorted(signal.times, [baseline_start_s - step / 2, baseline_end_s - step / 2]))
    after = slice(*np.searchsorted(signal.times, [start_s - step / 2, end_s - step / 2]))
    n_before = max(1, round((baseline_end_s - baseline_start_s) / step))
    n_after = max(1, round((end_s - start_s) / step))
    course = np.full(n_after, np.nan)
    values = signal.values[after][:n_after]
    course[: len(values)] = values
    base = signal.values[before]
    base = base[np.isfinite(base)]
    baseline = base.mean() if len(base) else np.nan
    # `invalid` is the share of missing input before gaps were filled.
    valid_before = (1 - signal.invalid[before]).sum() / n_before
    valid_after = (1 - signal.invalid[after]).sum() / n_after
    kept = (
        np.isfinite(baseline)
        and valid_before >= MIN_BASELINE_VALID_FRACTION
        and valid_after >= MIN_WINDOW_VALID
    )
    return course - baseline, bool(kept)


def keep_good_people(trials):
    """Kept trials of people with enough of them. `trials` has every trial, with a `kept` column."""
    usable = trials["kept"] & trials["peak"].notna()
    share = usable.groupby(trials["person"]).mean()
    counts = trials[usable].groupby(["person", "y"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=share.index, columns=[0, 1], fill_value=0)
    enough = share >= MIN_SHARE_KEPT
    nback = share.index.str.startswith("nback:")
    enough = enough | (nback & (counts.sum(axis=1) >= MIN_NBACK_TRIALS))
    good = share.index[enough & (counts.min(axis=1) >= MIN_PER_KIND)]
    return trials[usable & trials["person"].isin(good)].reset_index(drop=True)


def standardise_within_person(trials):
    """Each feature as a z-score of the person's own trials. Labels aren't used; missing is 0."""
    values = trials[list(FEATURES)]
    by_person = values.groupby(trials["person"])
    spread = by_person.transform("std").replace(0, np.nan)
    z = (values - by_person.transform("mean")) / spread
    return pd.DataFrame(z.fillna(0.0).to_numpy(), columns=FEATURES, index=trials.index)
