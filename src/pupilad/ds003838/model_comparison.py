"""Row 4, v2 change 4: nonlinear and time-course models (see results/redesign_log.md).

Four models on the same development people, folds and trials, each scored one trial at a time
and in sets of 5 trials (v2 change 1):

- logistic_v1: the v1 model, logistic regression on the 9 response features.
- gradient_boosting: shallow gradient-boosted trees on the same 9 features.
- time_course_logistic: logistic regression on the pupil time course itself, as 1 s bins of
  dilation: the first 10 s after the first digit and the last 6 s up to 2 s after the last
  digit, plus the load. Fixed length for every load.
- bilstm: a small bidirectional LSTM reading the whole time course from the first digit to 2 s
  after the last, at 5 Hz, plus the load.

The 9 locked test people are not used. Comparisons with logistic_v1 are paired (same trials,
same folds, same sets). Permutation tests shuffle labels within each person and rerun the
cross-validation; the BiLSTM is too slow for one, so only its CI is reported.
"""

import argparse
import json

import numpy as np
import pandas as pd

from pupilad.ds003838.load_decoding import FEATURE_SETS, MAIN, V2_BLOCK_SIZE, load_trials, trial_blocks
from pupilad.ds003838.loaders import load_ds003838_traces, load_ds003838_trials
from pupilad.ds003838.preprocess import BASELINE_S, DIGIT_SOA_S, OUTPUT_RATE_HZ, POST_SEQUENCE_S
from pupilad.evaluation import (
    auc_with_ci,
    cross_validated_scores,
    locked_split,
    logistic_model,
    paired_auc_difference,
    shuffle_within_people,
)
from pupilad.model.nonlinear import TraceBiLSTM, gradient_boosting
from pupilad.paths import DS003838_RESULTS
from sklearn.metrics import roc_auc_score

ONSET_INDEX = int(BASELINE_S * OUTPUT_RATE_HZ)  # traces start BASELINE_S before the first digit
LSTM_RATE_HZ = 5.0
STEP = int(OUTPUT_RATE_HZ / LSTM_RATE_HZ)
FIRST_S, LAST_S = 10, 6
MAX_LOAD = 13
PERMUTATIONS = {"logistic_v1": 200, "gradient_boosting": 50, "time_course_logistic": 200, "bilstm": 0}


def trial_courses(trials):
    """Dilation from the first digit to POST_SEQUENCE_S after the last, per kept trial (20 Hz)."""
    subjects = trials["subject"].unique().tolist()
    tables = load_ds003838_trials(subjects)
    traces = load_ds003838_traces(subjects)
    position = {}
    for subject, table in tables.groupby("subject", sort=False):
        for row, trial in enumerate(table["trial"]):
            position[(subject, trial)] = row
    courses = []
    for subject, trial, load in trials[["subject", "trial", "load"]].itertuples(index=False):
        n = int((DIGIT_SOA_S * load + POST_SEQUENCE_S) * OUTPUT_RATE_HZ)
        row = traces[subject][position[(subject, trial)]]
        courses.append(row[ONSET_INDEX : ONSET_INDEX + n].astype(float))
    return courses


def block_mean(values, size):
    usable = len(values) // size * size
    blocks = values[:usable].reshape(-1, size)
    with np.errstate(all="ignore"):
        means = np.nanmean(blocks, axis=1)
    return means


def time_course_bins(courses, loads):
    per_s = int(OUTPUT_RATE_HZ)
    rows = []
    for course, load in zip(courses, loads):
        seconds = block_mean(course, per_s)
        rows.append(np.concatenate([seconds[:FIRST_S], seconds[-LAST_S:], [load]]))
    return np.array(rows)


def lstm_matrix(courses, loads):
    width = int((DIGIT_SOA_S * MAX_LOAD + POST_SEQUENCE_S) * LSTM_RATE_HZ)
    X = np.full((len(courses), 2 + width), np.nan)
    for i, (course, load) in enumerate(zip(courses, loads)):
        steps = block_mean(course, STEP)
        X[i, 0] = len(steps)
        X[i, 1] = load / MAX_LOAD
        X[i, 2 : 2 + len(steps)] = steps
    return X


def models():
    return {
        "logistic_v1": logistic_model(),
        "gradient_boosting": gradient_boosting(),
        "time_course_logistic": logistic_model(),
        "bilstm": TraceBiLSTM(),
    }


def block_auc(y, scores, groups, k, n_bootstrap, seed):
    by, bs, bg = trial_blocks(y, scores, groups, k, seed)
    return auc_with_ci(by, bs, bg, n_bootstrap, seed), (by, bs, bg)


def run(trials, n_bootstrap=2000, seed=0, permutations=PERMUTATIONS, only=None):
    development, test = locked_split(np.sort(trials["subject"].unique()), None, seed=seed)
    dev = trials[trials["subject"].isin(development)].reset_index(drop=True)
    y, groups = dev["y"].to_numpy(), dev["subject"].to_numpy()
    courses = trial_courses(dev)
    inputs = {
        "logistic_v1": dev[FEATURE_SETS[MAIN]].to_numpy(float),
        "gradient_boosting": dev[FEATURE_SETS[MAIN]].to_numpy(float),
        "time_course_logistic": time_course_bins(courses, dev["load"].to_numpy()),
        "bilstm": lstm_matrix(courses, dev["load"].to_numpy()),
    }
    results, scores = {}, {}
    for name, model in models().items():
        if only and name not in only:
            continue
        X = inputs[name]
        scores[name] = cross_validated_scores(model, X, y, groups, seed=seed)
        entry = {}
        for k in (1, V2_BLOCK_SIZE):
            entry[f"trials_{k}"], _ = block_auc(y, scores[name], groups, k, n_bootstrap, seed)
        n_perm = permutations.get(name, 0)
        if n_perm:
            rng = np.random.default_rng(seed)
            null = {1: [], V2_BLOCK_SIZE: []}
            for _ in range(n_perm):
                shuffled = shuffle_within_people(y, groups, rng)
                s = cross_validated_scores(model, X, shuffled, groups, seed=seed)
                for k in null:
                    by, bs, _ = trial_blocks(shuffled, s, groups, k, seed)
                    null[k].append(roc_auc_score(by, bs))
            for k, values in null.items():
                values = np.array(values)
                entry[f"trials_{k}"].update(
                    chance_auc_mean=float(values.mean()),
                    p_above_chance=float((np.sum(values >= entry[f"trials_{k}"]["auc"]) + 1) / (n_perm + 1)),
                    n_permutations=n_perm,
                )
        results[name] = entry
    if "logistic_v1" in scores:
        for name in scores:
            if name == "logistic_v1":
                continue
            results[name]["vs_logistic_v1"] = {}
            for k in (1, V2_BLOCK_SIZE):
                by, bs_a, bg = trial_blocks(y, scores[name], groups, k, seed)
                _, bs_b, _ = trial_blocks(y, scores["logistic_v1"], groups, k, seed)
                results[name]["vs_logistic_v1"][f"trials_{k}"] = paired_auc_difference(
                    by, bs_a, bs_b, bg, n_bootstrap, seed
                )
    return {
        "row": 4,
        "version": "v2 change 4: nonlinear and time-course models",
        "n_development_people": int(len(development)),
        "n_development_trials": int(len(dev)),
        "test_people": test.tolist(),
        "models": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad model-comparison")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--output", default="row4_v2_models.json")
    args = parser.parse_args(argv)
    result = run(load_trials(), args.n_bootstrap, only=args.only)
    DS003838_RESULTS.mkdir(parents=True, exist_ok=True)
    (DS003838_RESULTS / args.output).write_text(json.dumps(result, indent=2) + "\n")
    for name, entry in result["models"].items():
        line = f"{name:22s}"
        for k in (1, V2_BLOCK_SIZE):
            r = entry[f"trials_{k}"]
            line += f"  {k} trial(s): {r['auc']:.3f} [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]"
            if "p_above_chance" in r:
                line += f" p {r['p_above_chance']:.3f}"
        if "vs_logistic_v1" in entry:
            d = entry["vs_logistic_v1"]["trials_1"]
            line += f"  vs v1 (1 trial) {d['difference']:+.3f} [{d['difference_ci95'][0]:+.3f}, {d['difference_ci95'][1]:+.3f}]"
        print(line)


if __name__ == "__main__":
    main()
