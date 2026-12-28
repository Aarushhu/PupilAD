"""Does the project's pupil cleaning work on recordings of people with MCI?

Step 3 of `docs/analysis_plan_tau_pupil.md`, which fixes the cleaning, rejection rules and tests
below before scoring. Data: Martinez-Flores (2026), Zenodo, doi:10.5281/zenodo.23160276, CC BY 4.0:
67 people with MCI, a visual oddball with 20% red targets, Tobii at 33 Hz, both eyes. The file has
the last 0.2 s of each trial's grey mask (7 samples) and the 2 s stimulus.

There is no healthy group, so nothing here compares MCI with healthy people. Only group summaries
are written; the per-person table stays in memory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pupilad.paths import MCI_ODDBALL_RAW, MCI_ODDBALL_RESULTS
from pupilad.preprocessing import ARTIFACT_PAD_S, MAX_DIAMETER_MM, MIN_DIAMETER_MM, clean_signal
from pupilad.signal import pad_mask
from pupilad.stats import bootstrap_ci, cohens_dz

RAW_FILE = "raw_samples_anonymized.csv.gz"
CLEAN_FILE = "preprocessed_accepted_trials.csv.gz"
RAW_MD5 = "e9f4275bc4714ef227bd8746a3d1a477"  # docs/datasets.md

RATE_HZ = 33.0
RESPONSE_S = 2.0
LATE_WINDOW_S = (0.5, 2.0)  # exploratory mean response
EXPECTED_SAMPLES = 74  # 7 mask + 67 stimulus samples at 33 Hz
MIN_BASELINE_SAMPLES = 4  # of 7
MAX_TRIAL_MISSING = 0.30  # same as ds003838
MIN_SHARE_KEPT, MIN_PER_TYPE = 0.5, 5  # same as the auditory oddball
MIN_AGREEMENT_R = 0.90
RETENTION_TARGET, RELIABILITY_TARGET = 0.85, 0.70  # rows 2 and 3, for reference only
N_BOOTSTRAP = 2000
EYES = ("left", "right")


def read_raw(path):
    path = Path(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != RAW_MD5:
        raise ValueError(f"{path.name} is not the file described in docs/datasets.md")
    return pd.read_csv(path)


def clean_eyes(person, size_limits=True, align_eyes=False):
    """Cleaned trace of both eyes on one grid, and which input samples no eye could supply."""
    times = person["timestamp"].to_numpy(float) / 1e6
    traces, invalid_by_eye = [], []
    for eye in EYES:
        size = person[f"{eye}EyePupilSize"].to_numpy(float)
        invalid = (person[f"{eye}EyeValidity"].to_numpy() > 0) | ~np.isfinite(size) | (size <= 0)
        if size_limits:
            invalid |= (size < MIN_DIAMETER_MM) | (size > MAX_DIAMETER_MM)
        signal = clean_signal(times, size, invalid, RATE_HZ)
        traces.append(signal.values)
        invalid_by_eye.append(pad_mask(times, invalid, ARTIFACT_PAD_S))
    traces = np.array(traces)
    if align_eyes:
        both = np.isfinite(traces).all(axis=0)
        if both.any():
            means = traces[:, both].mean(axis=1, keepdims=True)
            traces = traces - means + means.mean()
    usable = np.isfinite(traces)
    count = usable.sum(axis=0)
    total = np.where(usable, traces, 0).sum(axis=0)
    trace = np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)
    return signal.times, trace, np.logical_and(*invalid_by_eye)


def person_trials(person, **options):
    """One row per trial, plus the baseline-corrected course of each trial from 0 to 2 s."""
    person = person.sort_values("timestamp", kind="stable")
    grid, trace, missing = clean_eyes(person, **options)
    times = person["timestamp"].to_numpy(float) / 1e6
    in_mask = (person["epoch"] == "mask_baseline").to_numpy()
    numbers = person["trial"].to_numpy()
    points = int(RESPONSE_S * RATE_HZ) + 1
    rows, courses = [], []
    for trial in np.unique(numbers):
        here = numbers == trial
        onset = times[here & ~in_mask].min()
        start = times[here].min()
        before = (grid >= start - 0.5 / RATE_HZ) & (grid < onset)
        first = np.searchsorted(grid, onset)
        course = trace[first : first + points]
        course = np.pad(course, (0, points - len(course)), constant_values=np.nan)
        baseline_values = trace[before][np.isfinite(trace[before])]
        baseline = baseline_values.mean() if len(baseline_values) else np.nan
        course = course - baseline
        finite = np.isfinite(course)
        late = finite & (np.arange(points) / RATE_HZ >= LATE_WINDOW_S[0])
        n_valid = int((~missing[here]).sum())
        missing_share = max(0.0, 1 - n_valid / EXPECTED_SAMPLES)
        kept = (
            int((~missing[here & in_mask]).sum()) >= MIN_BASELINE_SAMPLES
            and missing_share <= MAX_TRIAL_MISSING
            and np.isfinite(baseline)
            and finite.any()
        )
        rows.append(
            {
                "participant": person["participant"].iloc[0],
                "trial": int(trial),
                "stimulus": person["stimulus"].to_numpy()[here][0],
                "peak": float(course[finite].max()) if finite.any() else np.nan,
                "late_mean": float(course[late].mean()) if late.any() else np.nan,
                "kept": bool(kept),
            }
        )
        courses.append(course)
    return pd.DataFrame(rows), np.array(courses)


def included_people(trials):
    kept = trials[trials["kept"]]
    share = trials.groupby("participant")["kept"].mean()
    counts = kept.groupby(["participant", "stimulus"]).size().unstack(fill_value=0)
    counts = counts.reindex(share.index, fill_value=0).reindex(
        columns=["Target", "Distractor"], fill_value=0
    )
    return share.index[(share >= MIN_SHARE_KEPT) & (counts.min(axis=1) >= MIN_PER_TYPE)]


def person_difference(trials, column="peak"):
    """Mean target minus mean distractor response for each person."""
    means = trials.groupby(["participant", "stimulus"])[column].mean().unstack()
    return (means["Target"] - means["Distractor"]).dropna()


def difference_test(differences):
    values = np.asarray(differences, dtype=float)
    test = stats.ttest_1samp(values, 0.0)
    return {
        "n_people": int(len(values)),
        "mean_mm": float(values.mean()),
        "mean_ci95": bootstrap_ci(values, np.mean, N_BOOTSTRAP, 0),
        "t": float(test.statistic),
        "p_two_sided": float(test.pvalue),
        "d_z": cohens_dz(values),
        "d_z_ci95": bootstrap_ci(values, cohens_dz, N_BOOTSTRAP, 0),
        "share_of_people_above_zero": float((values > 0).mean()),
    }


def pearson(pairs):
    return float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])


def agreement(ours, authors):
    pairs = pd.concat([ours, authors], axis=1, join="inner").dropna().to_numpy()
    return {
        "n_people": int(len(pairs)),
        "pearson_r": pearson(pairs),
        "pearson_r_ci95": bootstrap_ci(pairs, pearson, N_BOOTSTRAP, 0),
        "mean_ours_mm": float(pairs[:, 0].mean()),
        "mean_authors_mm": float(pairs[:, 1].mean()),
    }


def split_half(trials, column="peak"):
    """Odd vs even trials, Spearman-Brown corrected."""
    halves = [person_difference(trials[trials["trial"] % 2 == half], column) for half in (1, 0)]
    pairs = pd.concat(halves, axis=1, join="inner").dropna().to_numpy()
    r = pearson(pairs)
    return {"n_people": int(len(pairs)), "r_halves": r, "spearman_brown": 2 * r / (1 + r)}


def authors_trials(path):
    samples = pd.read_csv(path)
    samples = samples[samples["timestamp_ms"].between(0, 1000 * RESPONSE_S)]
    peak = samples.groupby(["participant", "trial", "stimulus"])["pupil_bc"].max()
    return peak.rename("peak").reset_index()


def process(raw, **options):
    tables, courses = [], []
    for _, person in raw.groupby("participant"):
        table, course = person_trials(person, **options)
        tables.append(table)
        courses.append(course)
    return pd.concat(tables, ignore_index=True), np.concatenate(courses)


def mean_courses(trials, courses, people):
    """Mean over people of each person's mean course, by stimulus (mm)."""
    out = {"time_s": (np.arange(courses.shape[1]) / RATE_HZ).round(4).tolist()}
    for stimulus in ("Target", "Distractor"):
        by_person = []
        for person in people:
            use = (
                (trials["participant"] == person) & (trials["stimulus"] == stimulus) & trials["kept"]
            ).to_numpy()
            stack = courses[use]
            count = np.isfinite(stack).sum(axis=0)
            total = np.nansum(stack, axis=0)
            by_person.append(np.where(count > 0, total / np.maximum(count, 1), np.nan))
        by_person = np.array(by_person)
        out[stimulus.lower()] = {
            "mean": np.nanmean(by_person, axis=0).tolist(),
            "sem": (np.nanstd(by_person, axis=0, ddof=1) / np.sqrt(len(by_person))).tolist(),
        }
    return out


def analyse(trials, authors):
    people = included_people(trials)
    used = trials[trials["kept"] & trials["participant"].isin(people)]
    ours = person_difference(used)
    test = difference_test(ours)
    match = agreement(ours, person_difference(authors))
    return used, people, {
        "people_included": int(len(people)),
        "target_minus_distractor": test,
        "targets_widen_more_met": bool(test["p_two_sided"] < 0.05 and test["mean_mm"] > 0),
        "agreement_with_authors": match,
        "agreement_met": bool(match["pearson_r"] >= MIN_AGREEMENT_R),
    }


def run(raw, authors):
    trials, courses = process(raw)
    used, people, main_result = analyse(trials, authors)
    ours_kept = float(trials["kept"].mean())
    authors_kept = len(authors) / len(trials)
    result = {
        "question": "Does the project's cleaning work on recordings of people with MCI?",
        "source": "Martinez-Flores (2026), doi:10.5281/zenodo.23160276, CC BY 4.0",
        "claim": "checks the pipeline on people with MCI; it can't show MCI vs healthy",
        "n_people": int(trials["participant"].nunique()),
        "n_trials": int(len(trials)),
        "primary": main_result,
        "trials_kept": {
            "ours": ours_kept,
            "authors": authors_kept,
            "differs_by_more_than_10_points": bool(abs(ours_kept - authors_kept) > 0.10),
            "ours_among_included_people": float(
                trials.loc[trials["participant"].isin(people), "kept"].mean()
            ),
            "row_2_target": RETENTION_TARGET,
        },
        "split_half": {**split_half(used), "row_3_target": RELIABILITY_TARGET},
        "authors_own_file": {
            "target_minus_distractor": difference_test(person_difference(authors)),
            "split_half": split_half(authors),
        },
        "exploratory_late_mean": difference_test(person_difference(used, "late_mean")),
        "sensitivity": {
            "eyes_aligned": analyse(process(raw, align_eyes=True)[0], authors)[2],
            "no_size_limits": analyse(process(raw, size_limits=False)[0], authors)[2],
        },
        "mean_course_mm": mean_courses(trials, courses, people),
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad mci-oddball")
    parser.add_argument("--input", type=Path, default=MCI_ODDBALL_RAW, help="folder with both files")
    parser.add_argument("--output", type=Path, default=MCI_ODDBALL_RESULTS / "summary.json")
    args = parser.parse_args(argv)
    result = run(read_raw(args.input / RAW_FILE), authors_trials(args.input / CLEAN_FILE))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "mean_course_mm"}, indent=2))


if __name__ == "__main__":
    main()
