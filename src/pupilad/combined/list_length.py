"""Longer vs shorter digit lists in ds008302. Rules: docs/analysis_plan_list_length.md.

`pupilad list-length extract` writes one per-person table, which stays on this computer.
`pupilad list-length score` scores the training people; `--run-test` is meant to be used once.
`pupilad list-length simulated` checks the code on made-up people.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from pupilad.combined.features import (
    FEATURES,
    keep_good_people,
    standardise_within_person,
    trial_course,
)
from pupilad.combined.model import (
    ALPHA,
    MAIN_SET,
    N_BOOTSTRAP,
    N_SHUFFLES,
    SET_SIZES,
    TARGET_AUC,
    checksum,
    fit,
    out_of_fold,
    person_folds,
    score_sets,
    sets_of,
    split_people,
    trial_weights,
)
from pupilad.combined.sources import GRID_HZ, clean_both_eyes, table_row
from pupilad.paths import RESULTS_DIR

DATASET = "list_length"
TABLE = f"{DATASET}.parquet"
OUTPUT = RESULTS_DIR / DATASET
DIGIT_S = 2.0  # one digit every 2 s (dataset README and event files)
BASELINE_S = 1.0  # engineering choice: the settled half of the 2 s fixation
MIN_CONFIDENCE = 0.6  # Pupil Labs default for usable samples (docs.pupil-labs.com/core)
BLOCK_TRIALS = 10  # dataset README
MIN_PAIR_KEPT = 3  # engineering choice
WINDOWS = ("whole", "same_time")
EVENT_COLUMNS = ["onset", "duration", "kind", "message"]
SAMPLE_COLUMNS = {"timestamp": "time", "pupil_size": "size", "confidence": "confidence"}


def read_trials(events):
    """One row per list: block number, list length and time of the first digit."""
    rows, block = [], 0
    for onset, kind, message in zip(events["onset"], events["kind"], events["message"]):
        if kind == "new_block":
            block += 1
        elif kind == "block_onset":  # in this dataset, the fixation that starts each list
            rows.append({"block": block, "length": int(message) - 100, "first_digit": np.nan})
        elif kind == "digit" and rows and np.isnan(rows[-1]["first_digit"]):
            rows[-1]["first_digit"] = float(onset)
    return pd.DataFrame(rows, columns=["block", "length", "first_digit"])


def alternating_pairs(lengths, first_step):
    """Starts of non-overlapping neighbouring blocks that go up, down, up... by one digit."""
    starts, i, step = [], 0, first_step
    while i < len(lengths) - 1:
        if lengths[i + 1] - lengths[i] == step:
            starts.append(i)
            i, step = i + 2, -step
        else:
            i += 1
    return starts[: len(starts) // 2 * 2]


def block_pairs(trials):
    """The person's lists that belong to a pair, with pair, y (1 = longer) and second (0/1)."""
    lengths = [
        int(b["length"].iloc[0]) if len(b) == BLOCK_TRIALS and b["length"].nunique() == 1 else np.nan
        for _, b in trials.groupby("block")
    ]
    names = list(trials.groupby("block").groups)
    starts = max(alternating_pairs(lengths, 1), alternating_pairs(lengths, -1), key=len)
    parts = []
    for pair, i in enumerate(starts):
        for second in (0, 1):
            part = trials[trials["block"] == names[i + second]]
            shorter = min(lengths[i], lengths[i + 1])
            parts.append(
                part.assign(pair=pair, second=second, shorter=shorter, y=part["length"] - shorter)
            )
    return pd.concat(parts) if parts else trials.iloc[:0]


def read_person(folder):
    """Every list of a person and their cleaned pupil signal, or None if there is no size in mm."""
    folder = Path(folder)
    person = folder.name
    files = sorted((folder / "beh").glob("*_task-memory_recording-eye?_physio.tsv.gz"))
    if not files:
        return None
    # The files have no header; the description next to each one lists its columns.
    columns = [
        json.loads(Path(str(f).replace(".tsv.gz", ".json")).read_text(encoding="utf-8"))["Columns"]
        for f in files
    ]
    if any("pupil_size" not in c for c in columns):
        print(f"{person}: no pupil size in mm, left out", flush=True)
        return None
    # Both eyes have the same events and the same clock.
    path = str(files[0]).replace("_physio.tsv.gz", "_physioevents.tsv.gz")
    events = pd.read_csv(path, sep="\t", names=EVENT_COLUMNS, dtype={"message": str})
    trials = read_trials(events)
    eyes, clock = [], None
    for path, names in zip(files, columns):
        eye = pd.read_csv(path, sep="\t", names=names, usecols=list(SAMPLE_COLUMNS))
        eye = eye.rename(columns=SAMPLE_COLUMNS)
        eye = eye[np.isfinite(eye["time"])].sort_values("time").drop_duplicates("time")
        clock = eye["time"].to_numpy() if clock is None else clock
        eyes.append(on_clock(clock, eye))
    return trials, clean_both_eyes(clock, eyes)


def person_rows(folder):
    person = read_person(folder)
    if person is None:
        return []
    trials, signal = person
    return trial_rows(signal, block_pairs(trials), Path(folder).name)


def on_clock(clock, eye):
    """The nearest sample of an eye at each time of the first eye's clock."""
    times = eye["time"].to_numpy()
    after = np.clip(np.searchsorted(times, clock), 1, len(times) - 1)
    nearest = np.where(clock - times[after - 1] < times[after] - clock, after - 1, after)
    close = np.abs(times[nearest] - clock) <= 1 / GRID_HZ
    size = eye["size"].to_numpy(float)[nearest]
    valid = close & (eye["confidence"].to_numpy(float)[nearest] >= MIN_CONFIDENCE)
    return size, valid


def trial_rows(signal, trials, person):
    rows = []
    for number, t in zip(trials.index, trials.to_dict("records")):
        onset = t["first_digit"]
        if not np.isfinite(onset):
            continue
        for window, digits in zip(WINDOWS, (t["length"], t["shorter"])):
            course, kept = trial_course(
                signal, onset, onset + DIGIT_S * digits, onset - BASELINE_S, onset
            )
            row = table_row(DATASET, person, "young", number, t["y"], kept, course)
            rows.append({**row, "window": window, "pair": t["pair"], "second": t["second"]})
    return rows


def usable(table, window):
    """Kept lists of one window. A pair needs a few of each length; a person, half of their lists."""
    trials = table[table["window"] == window].reset_index(drop=True)
    good = trials["kept"] & trials["peak"].notna()
    counts = [good.where(trials["y"] == y, False).groupby([trials["person"], trials["pair"]])
              .transform("sum") for y in (0, 1)]
    trials["kept"] = good & (np.minimum(*counts) >= MIN_PAIR_KEPT)
    return keep_good_people(trials)


def pair_names(trials):
    return trials["person"] + "/" + trials["pair"].astype(str)


def standardise_within_pair(trials):
    return standardise_within_person(trials.assign(person=pair_names(trials)))


def swap_pairs(trials, y, rng):
    """Labels swapped in a random half of the pairs. The lists of a block stay together."""
    codes, pairs = pd.factorize(pair_names(trials))
    return np.where(rng.random(len(pairs))[codes] < 0.5, 1 - y, y)


def shuffled(trials, X, y, folds, seed):
    y = swap_pairs(trials, y, np.random.default_rng(seed))
    scores = out_of_fold(X, y, trial_weights(trials, y), folds)
    return [score_sets(sets_of(trials, y, scores, k), 0)["mean_auc"] for k in SET_SIZES]


def tidy(scored):
    """One dataset only, so the five-dataset averages are dropped."""
    return scored["datasets"][DATASET]


def score_all(trials, y, scores, n_bootstrap):
    return {str(k): tidy(score_sets(sets_of(trials, y, scores, k), n_bootstrap)) for k in SET_SIZES}


def cross_validate(trials, n_bootstrap=N_BOOTSTRAP, n_shuffles=N_SHUFFLES, jobs=1):
    X, y = standardise_within_pair(trials).to_numpy(), trials["y"].to_numpy()
    folds = person_folds(trials)
    scores = out_of_fold(X, y, trial_weights(trials, y), folds)
    results = score_all(trials, y, scores, n_bootstrap)
    if n_shuffles:
        null = np.array(
            Parallel(n_jobs=jobs)(
                delayed(shuffled)(trials, X, y, folds, 1000 + i) for i in range(n_shuffles)
            )
        )
        for chance, result in zip(null.T, results.values()):
            result["chance"] = {
                "mean": float(chance.mean()),
                "range_95": [float(q) for q in np.percentile(chance, [2.5, 97.5])],
                "p": float((np.sum(chance >= result["auc"]) + 1) / (n_shuffles + 1)),
            }
    return results


def digit_span_model(trials, table, n_bootstrap=N_BOOTSTRAP):
    """Memorize vs listen model, from the digit span training people, scored on list length."""
    source = keep_good_people(table)
    source = source[~source["person"].isin(split_people(source))].reset_index(drop=True)
    y = source["y"].to_numpy()
    model = fit(standardise_within_person(source).to_numpy(), y, trial_weights(source, y))
    scores = model.decision_function(standardise_within_pair(trials).to_numpy())
    return score_all(trials, trials["y"].to_numpy(), scores, n_bootstrap)


def score_test(train, test, n_bootstrap=N_BOOTSTRAP):
    y = train["y"].to_numpy()
    model = fit(standardise_within_pair(train).to_numpy(), y, trial_weights(train, y))
    scores = model.decision_function(standardise_within_pair(test).to_numpy())
    return score_all(test, test["y"].to_numpy(), scores, n_bootstrap)


def run(table, digit_span=None, run_test=False, jobs=1, n_bootstrap=N_BOOTSTRAP, n_shuffles=N_SHUFFLES):
    trials = {w: usable(table, w) for w in WINDOWS}
    test_people = split_people(trials["whole"])  # drawn once; both windows use the same people
    everyone = set(trials["whole"]["person"])
    train, test = {}, {}
    for w, part in trials.items():
        part = part[part["person"].isin(everyone)]
        in_test = part["person"].isin(test_people)
        train[w], test[w] = (part[m].reset_index(drop=True) for m in (~in_test, in_test))
    main_window = train["whole"]
    cv = {
        w: cross_validate(train[w], n_bootstrap, n_shuffles, jobs) for w in WINDOWS
    }
    result = {
        "plan": "docs/analysis_plan_list_length.md",
        "n_people": {"train": int(main_window["person"].nunique()), "test": len(test_people)},
        "n_lists_train": len(main_window),
        "test_people_sha256": checksum(test_people),
        "features": list(FEATURES),
        "cross_validation": cv,
        "order_only_auc": float(roc_auc_score(main_window["y"], main_window["second"])),
    }
    if n_shuffles:
        result["works"] = bool(cv["whole"]["1"]["chance"]["p"] < ALPHA)
    result["reaches_goal"] = bool(cv["whole"][str(MAIN_SET)]["auc"] >= TARGET_AUC)
    if digit_span is not None:
        result["digit_span_model"] = digit_span_model(main_window, digit_span, n_bootstrap)
    result["test"] = (
        {w: score_test(train[w], test[w], n_bootstrap) for w in WINDOWS} if run_test else "locked"
    )
    return result


def made_up_table(planted_mm, seed=0, people=120, pairs=6):
    """SIMULATED people. Every list has a rise and a slow drift; longer lists rise a bit more."""
    rng = np.random.default_rng(seed)
    rows = []
    for person in range(people):
        for pair in range(pairs):
            for second in (0, 1):
                y = second if pair % 2 == 0 else 1 - second
                for i in range(BLOCK_TRIALS):
                    course = rng.normal(size=60).cumsum() * 0.10 / np.sqrt(30)
                    course += (0.1 + planted_mm * y - 0.005 * (2 * pair + second)) * np.linspace(0, 1, 60)
                    trial = 100 * pair + BLOCK_TRIALS * second + i
                    row = table_row(DATASET, f"made-up-{person}", "none", trial, y,
                                    rng.random() > 0.1, course)
                    rows += [{**row, "window": w, "pair": pair, "second": second} for w in WINDOWS]
    return pd.DataFrame(rows)


def simulated():
    result = {"SIMULATED": "made-up people; checks the code, says nothing about real people"}
    for name, planted in (("planted", 0.05), ("nothing_planted", 0.0)):
        r = run(made_up_table(planted), run_test=True, n_bootstrap=200, n_shuffles=0)
        result[name] = {
            "planted_mm": planted,
            "people": r["n_people"],
            "order_only_auc": r["order_only_auc"],
            "auc": {
                k: {"cross_validation": r["cross_validation"]["whole"][k]["auc"],
                    "test": r["test"]["whole"][k]["auc"],
                    "test_ci95": r["test"]["whole"][k]["auc_ci95"]}
                for k in map(str, SET_SIZES)
            },
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad list-length")
    parser.add_argument("step", choices=("extract", "score", "simulated"))
    parser.add_argument("--input", type=Path, help="dataset folder, or folder with the tables")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--run-test", action="store_true", help="score the locked people (once)")
    args = parser.parse_args(argv)
    if args.step != "simulated" and args.input is None:
        parser.error("--input is needed")
    if args.step == "extract" and args.output == OUTPUT:
        parser.error("--output is needed: a folder outside git")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.step == "extract":
        parts = Parallel(n_jobs=args.jobs)(
            delayed(person_rows)(p) for p in sorted(args.input.glob("sub-*"))
        )
        table = pd.DataFrame([row for part in parts for row in part])
        table.to_parquet(args.output / TABLE, index=False)
        # Counts only: no pupil result is printed here.
        whole = table[table["window"] == "whole"]
        print(f"{whole['person'].nunique()} people, {len(whole)} lists, {whole['kept'].mean():.1%} kept; "
              f"{usable(table, 'whole')['person'].nunique()} people usable")
        return
    if args.step == "simulated":
        name, result = "simulated_check.json", simulated()
    else:
        digit_span = args.input / "digit_span.parquet"
        result = run(
            pd.read_parquet(args.input / TABLE),
            pd.read_parquet(digit_span) if digit_span.exists() else None,
            args.run_test,
            args.jobs,
        )
        name = "with_test.json" if args.run_test else "summary.json"
    (args.output / name).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(name, "written")


if __name__ == "__main__":
    main()
