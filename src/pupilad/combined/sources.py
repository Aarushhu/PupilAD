"""Trial tables of the five datasets in one format: person, group, trial, y, kept, ten features.

`pupilad combined-extract --dataset nback --input <folder> --output <folder>` writes
`<dataset>.parquet`. These are per-person tables: they stay on this computer, never in git.
Windows, labels and rules are in docs/analysis_plan_combined.md.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pupilad.combined.features import trial_course, window_features
from pupilad.preprocessing import MAX_DIAMETER_MM, MIN_DIAMETER_MM, CleanSignal, clean_signal

RESPONSE_S = 2.0
GRID_HZ = 50.0  # engineering choice; the 4 Hz low-pass needs far less

# N-back: Robison & Garner, OSF eacu5. Gazepoint GP3 HD, about 60 or 150 Hz.
NBACK_BASELINE_S = 0.2  # the authors' baseline: last 200 ms of the fixation screen
NBACK_COLUMNS = ["TIME", "LPMM", "LPMMV", "RPMM", "RPMMV", "USER"]
NBACK_NAME = re.compile(r"n_back_eye_(\d+)\.tsv$")
# Stroop: no recording before the item, so its first 0.2 s is the baseline (see the plan).
STROOP_BASELINE_S = 0.2


def table_row(dataset, person, group, trial, y, kept, course):
    return {
        "dataset": dataset,
        "person": f"{dataset}:{person}",
        "group": group,
        "trial": int(trial),
        "y": int(y),
        "kept": bool(kept),
        **window_features(course),
    }


def nback_onsets(screen, times):
    """Digit onset times in trial order. A trial is a fixation screen followed by a digit."""
    screen = np.asarray(screen, dtype=object)
    previous = np.concatenate([[None], screen[:-1]])
    fixation = np.flatnonzero((screen == "FIXATION") & (previous != "FIXATION"))
    digit = np.flatnonzero((screen == "DIGIT") & (previous != "DIGIT"))
    trial = np.searchsorted(fixation, digit)  # trial number: fixation screens seen so far
    onsets = np.full(len(fixation), np.nan)
    first = pd.Series(digit).groupby(trial).first()
    first = first[first.index > 0]
    onsets[first.index.to_numpy() - 1] = np.asarray(times)[first.to_numpy()]
    return onsets


def clean_both_eyes(times, eyes):
    """Mean of the eyes that are usable at each moment. `eyes` is a list of (size mm, valid).

    Each eye is first shifted to the same average, so the trace doesn't jump when one is lost.
    """
    signals = []
    for size, valid in eyes:
        invalid = ~(valid & (size >= MIN_DIAMETER_MM) & (size <= MAX_DIAMETER_MM))
        signals.append(clean_signal(times, size, invalid, GRID_HZ))
    values = np.array([s.values for s in signals])
    both = np.isfinite(values).all(axis=0)
    if both.any():
        means = values[:, both].mean(axis=1, keepdims=True)
        values = values - means + means.mean()
    usable = np.isfinite(values)
    count = usable.sum(axis=0)
    total = np.where(usable, values, 0).sum(axis=0)
    mean = np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)
    invalid = np.min([s.invalid for s in signals], axis=0)
    return CleanSignal(signals[0].times, mean, invalid, float(1 - invalid.mean()))


def nback_person(path, behaviour):
    person = int(NBACK_NAME.search(Path(path).name).group(1))
    mine = behaviour[behaviour["subject"] == person]
    if mine.empty:
        return []
    eye = pd.read_csv(path, sep="\t", usecols=NBACK_COLUMNS, dtype={"USER": str})
    times = eye["TIME"].to_numpy(float)
    order = np.concatenate([[True], np.diff(np.maximum.accumulate(times)) > 0])
    eye, times = eye[order], times[order]
    onsets = nback_onsets(eye["USER"].to_numpy(), times)
    if len(onsets) < mine["trial"].max():
        print(f"n-back {person}: {len(onsets)} trials in the eye file, not matched", flush=True)
        return []
    signal = clean_both_eyes(
        times, [(eye[c].to_numpy(float), eye[f"{c}V"].to_numpy() == 1) for c in ("LPMM", "RPMM")]
    )
    rows = []
    for trial, kind in zip(mine["trial"], mine["trial_type_corrected"]):
        onset = onsets[int(trial) - 1]
        if kind not in ("target", "non-target") or not np.isfinite(onset):
            continue
        course, kept = trial_course(
            signal, onset, onset + RESPONSE_S, onset - NBACK_BASELINE_S, onset
        )
        rows.append(table_row("nback", person, "young", trial, kind == "target", kept, course))
    return rows


def nback(folder, jobs):
    folder = Path(folder) / "Data" / "N-back"
    behaviour = pd.read_csv(folder / "n_back_behavior.csv", encoding="utf-8-sig")
    paths = sorted((folder / "Eye").glob("n_back_eye_*.tsv"))
    return Parallel(n_jobs=jobs)(delayed(nback_person)(p, behaviour) for p in paths)


def oddball_run(row):
    from pupilad.oddball.preprocess import BASELINE_S, run_trials

    try:
        table, signal = run_trials(row, with_signal=True)
    except Exception as error:  # a broken file shouldn't stop the other runs
        print(f"skipped {Path(row['edf']).name}: {error}", flush=True)
        return []
    rows = []
    for number, trial in enumerate(table.to_dict("records")):
        onset = trial["onset_s"]
        if not isinstance(trial["stimulus"], str) or not np.isfinite(onset):
            continue
        course, kept = trial_course(signal, onset, onset + RESPONSE_S, onset - BASELINE_S, onset)
        kept = kept and not trial["shock_in_window"]
        rows.append(
            table_row(
                "oddball",
                f"{row['group']}-{row['subject']}",
                row["group"],
                1000 * (2 * row["run"] + int(row["threat"])) + number,
                trial["stimulus"] != "standard",
                kept,
                course,
            )
        )
    return rows


def oddball(folder, jobs):
    from pupilad.oddball.loaders import recordings

    runs = recordings(folder)
    runs = runs[runs["task"] == "active"].to_dict("records")
    return Parallel(n_jobs=jobs)(delayed(oddball_run)(row) for row in runs)


def mci(folder, jobs):
    from pupilad.mci_oddball import RATE_HZ, RAW_FILE, included_people, process, read_raw

    trials, courses = process(read_raw(Path(folder) / RAW_FILE))
    people = included_people(trials)
    points = int(RESPONSE_S * RATE_HZ)
    return [
        [
            table_row("mci", t["participant"], "mci", t["trial"], t["stimulus"] == "Target",
                      t["kept"], course[:points])
            for t, course in zip(trials.to_dict("records"), courses)
            if t["participant"] in people
        ]
    ]


def stroop_item(samples, y):
    times = samples["time_s"].to_numpy(float)
    size = samples["pupil_mm"].to_numpy(float)
    invalid = samples["blink"].to_numpy() | ~((size >= MIN_DIAMETER_MM) & (size <= MAX_DIAMETER_MM))
    signal = clean_signal(times, size, invalid, GRID_HZ)
    if len(signal.times) < 2:
        return None
    return trial_course(signal, 0.0, RESPONSE_S, 0.0, STROOP_BASELINE_S)


def stroop(folder, jobs):
    """`folder` is the derived Stroop folder with samples/SNI_*.parquet (single-item task)."""
    from pupilad.stroop.loaders import excluded

    rows = []
    for condition, y in (("INC", 1), ("CTR", 0)):
        samples = pd.read_parquet(Path(folder) / "samples" / f"SNI_{condition}.parquet")
        for (person, trial), item in samples.groupby(["subject", "trial"], sort=False):
            if excluded(person, "SNI"):
                continue
            result = stroop_item(item, y)
            if result is not None:
                course, kept = result
                rows.append(table_row("stroop", person, "young", 1000 * y + trial, y, kept, course))
    return [rows]


def digit_span(folder, jobs):
    """`folder` is the derived ds003838 folder: features by trial (who and what is kept) and traces."""
    from pupilad.ds003838.preprocess import DIGIT_SOA_S
    from pupilad.ds003838.pupil_features import TRACE_TIMES

    used = pd.read_csv(Path(folder) / "pupil_features_by_trial.csv")
    rows = []
    for person, mine in used.groupby("subject"):
        table = pd.read_csv(Path(folder) / "trials" / f"{person}_trials.csv")
        traces = np.load(Path(folder) / "trials" / f"{person}_traces.npy")
        at = {trial: i for i, trial in enumerate(table["trial"])}
        for trial, condition, load in zip(mine["trial"], mine["condition"], mine["load"]):
            window = (TRACE_TIMES >= -1e-6) & (TRACE_TIMES < DIGIT_SOA_S * load - 1e-6)
            course = traces[at[trial]][window]
            rows.append(
                table_row("digit_span", person, "young", trial, condition == "memory", True, course)
            )
    return [rows]


SOURCES = {
    "digit_span": digit_span,
    "nback": nback,
    "oddball": oddball,
    "mci": mci,
    "stroop": stroop,
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad combined-extract")
    parser.add_argument("--dataset", choices=SOURCES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="folder outside git")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    parts = SOURCES[args.dataset](args.input, args.jobs)
    table = pd.DataFrame([row for part in parts for row in part])
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.output / f"{args.dataset}.parquet", index=False)
    # Counts only: no pupil result is printed here.
    print(
        f"{args.dataset}: {table['person'].nunique()} people, {len(table)} trials, "
        f"{table['kept'].mean():.1%} kept"
    )


if __name__ == "__main__":
    main()
