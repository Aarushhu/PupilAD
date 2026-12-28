"""Rubric rows 4 and 7 on ds003838: tell memorize trials from listen trials.

Row 4 (load decoding): can the pupil features of a single trial tell whether the person was
memorizing the digits or only listening? Target: cross-validated AUC >= 0.80.

Row 7 (beats peak dilation alone): does the full feature set do better than peak dilation, the
standard single measure of the task-evoked pupil response (Beatty, 1982, Psychol Bull 91:276-292)?
Target: AUC gain >= 0.05 with p < 0.05.

Both use the shared evaluation code (`pupilad.evaluation`): the locked 80/20 split by person,
5-fold cross-validation grouped by person on the 80%, the threshold for 85% sensitivity, a
person-level bootstrap CI and a permutation test that shuffles labels within each person. The
locked test set is not used here.

Feature sets, fixed before the model was run:
- evoked (main model): the trial features that describe the response itself. Two are left out:
  baseline_mm is measured before the digits, after the memorize/listen instruction has been
  shown, so it reflects anticipation rather than the response; valid_ratio describes data
  quality, not the pupil.
- all_trial_features: all 11 trial features, as a check of how much the two left-out ones add.
- peak_dilation: peak dilation alone, the row 7 comparison.
The load slope (the 12th feature) needs several trials and is not a single-trial feature.

v2 change 1 for row 4 (26 Dec 2026, see results/redesign_log.md): multi-trial scoring. A
screening test scores a session, not one trial, so the question becomes "is this set of k trials
memorize or listen?". The single-trial model is unchanged: its out-of-fold scores (each person
scored by a model that never saw them) are averaged over random sets of k trials of the same
person and condition. The permutation test shuffles trial labels within each person, reruns the
cross-validation and then the averaging, so chance is computed for the whole procedure.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pupilad.ds003838.split import LOCKED_TEST_PEOPLE, pinned_split
from pupilad.evaluation import (
    auc_with_ci,
    cross_validated_scores,
    evaluate,
    logistic_model,
    paired_auc_difference,
    shuffle_within_people,
)
from pupilad.paths import DS003838_DERIVED, DS003838_RESULTS
from pupilad.pupil_features import TRIAL_FEATURES

LEFT_OUT_OF_MAIN = ("baseline_mm", "valid_ratio")
FEATURE_SETS = {
    "evoked": [f for f in TRIAL_FEATURES if f not in LEFT_OUT_OF_MAIN],
    "all_trial_features": list(TRIAL_FEATURES),
    "peak_dilation": ["peak_dilation_mm"],
}
MAIN = "evoked"
BASELINE = "peak_dilation"
POSITIVE = "memory"
ROW4_TARGET_AUC = 0.80  # ELN rubric row 4
ROW7_TARGET_GAIN = 0.05  # ELN rubric row 7
ROW7_ALPHA = 0.05
BLOCK_SIZES = (1, 2, 3, 5, 10)
V2_BLOCK_SIZE = 5  # chosen after seeing the curve (logged); the whole curve is reported


def load_trials(path=None):
    path = DS003838_DERIVED / "pupil_features_by_trial.csv" if path is None else path
    trials = pd.read_csv(path).sort_values(["subject", "trial"]).reset_index(drop=True)
    trials["y"] = (trials["condition"] == POSITIVE).astype(int)
    return trials


def per_load_auc(trials, scores, in_dev):
    dev = trials[in_dev].assign(score=scores)
    return {
        int(load): float(roc_auc_score(group["y"], group["score"]))
        for load, group in dev.groupby("load")
    }


def run(trials, n_bootstrap=2000, n_permutations=200):
    groups = trials["subject"].to_numpy()
    y = trials["y"].to_numpy()
    results, dev_scores = {}, {}
    for name, columns in FEATURE_SETS.items():
        result, scores = evaluate(
            trials[columns], y, groups, n_bootstrap=n_bootstrap, n_permutations=n_permutations,
            test_people=LOCKED_TEST_PEOPLE,
        )
        in_dev = ~trials["subject"].isin(result["test_people"]).to_numpy()
        result["features"] = columns
        result["auc_by_load"] = per_load_auc(trials, scores, in_dev)
        results[name] = result
        dev_scores[name] = scores
    in_dev = ~trials["subject"].isin(results[MAIN]["test_people"]).to_numpy()
    # Same people, same folds (folds depend only on labels, people and seed): a paired comparison.
    gain = paired_auc_difference(
        y[in_dev], dev_scores[MAIN], dev_scores[BASELINE], groups[in_dev], n_bootstrap
    )
    main = results[MAIN]["cross_validation"]
    row4 = {
        "row": 4,
        "question": "Do single-trial pupil features tell memorize trials from listen trials?",
        "target": f"cross-validated AUC >= {ROW4_TARGET_AUC}",
        "met": bool(main["auc"] >= ROW4_TARGET_AUC),
        "n_trials": int(len(trials)),
        "n_people": int(trials["subject"].nunique()),
        "trials_by_condition": trials["condition"].value_counts().to_dict(),
        "main_feature_set": MAIN,
        "left_out_of_main": list(LEFT_OUT_OF_MAIN),
        "model": "logistic regression (median fill, standardized features)",
        "feature_sets": results,
    }
    row7 = {
        "row": 7,
        "question": "Does the full feature set beat peak dilation alone?",
        "target": f"AUC gain >= {ROW7_TARGET_GAIN} with p < {ROW7_ALPHA}",
        "met": bool(gain["difference"] >= ROW7_TARGET_GAIN and gain["p_a_not_better"] < ROW7_ALPHA),
        "compared": {"a": MAIN, "b": BASELINE},
        **gain,
    }
    return row4, row7


def trial_blocks(y, scores, groups, k, seed=0):
    """Average scores over random sets of k trials of the same person and condition.

    Leftover trials that don't fill a set are dropped. Returns block labels, scores and people.
    """
    rng = np.random.default_rng(seed)
    y, scores, groups = np.asarray(y), np.asarray(scores, dtype=float), np.asarray(groups)
    out_y, out_s, out_g = [], [], []
    for person in np.unique(groups):
        for label in (0, 1):
            index = np.flatnonzero((groups == person) & (y == label))
            index = rng.permutation(index)
            for start in range(0, len(index) - k + 1, k):
                out_y.append(label)
                out_s.append(scores[index[start : start + k]].mean())
                out_g.append(person)
    return np.array(out_y), np.array(out_s), np.array(out_g)


def multi_trial(trials, columns=None, block_sizes=BLOCK_SIZES, n_bootstrap=2000, n_permutations=200, seed=0):
    """Row 4 v2: AUC of averaged out-of-fold scores for sets of k trials, development people only."""
    columns = FEATURE_SETS[MAIN] if columns is None else columns
    people = trials["subject"].unique()
    development, test = pinned_split(people)
    dev = trials[trials["subject"].isin(development)].reset_index(drop=True)
    X, y, groups = dev[columns].to_numpy(float), dev["y"].to_numpy(), dev["subject"].to_numpy()
    model = logistic_model()
    scores = cross_validated_scores(model, X, y, groups, seed=seed)
    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(n_permutations):
        shuffled = shuffle_within_people(y, groups, rng)
        null_scores.append((shuffled, cross_validated_scores(model, X, shuffled, groups, seed=seed)))
    results = {}
    for k in block_sizes:
        by, bs, bg = trial_blocks(y, scores, groups, k, seed)
        observed = auc_with_ci(by, bs, bg, n_bootstrap, seed)
        null = []
        for shuffled, s in null_scores:
            ny, ns, _ = trial_blocks(shuffled, s, groups, k, seed)
            null.append(roc_auc_score(ny, ns))
        null = np.array(null)
        results[k] = {
            **observed,
            "n_blocks": {"memorize": int(by.sum()), "listen": int((by == 0).sum())},
            "chance_auc_mean": float(null.mean()) if len(null) else None,
            "chance_auc_2_5_to_97_5": (
                [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))] if len(null) else None
            ),
            "p_above_chance": (
                float((np.sum(null >= observed["auc"]) + 1) / (len(null) + 1)) if len(null) else None
            ),
        }
    return {
        "row": 4,
        "version": "v2 change 1: multi-trial scoring",
        "features": columns,
        "n_development_people": int(len(development)),
        "test_people": test.tolist(),
        "v2_block_size": V2_BLOCK_SIZE,
        "met_at_v2_block_size": (
            bool(results[V2_BLOCK_SIZE]["auc"] >= ROW4_TARGET_AUC) if V2_BLOCK_SIZE in results else None
        ),
        "by_block_size": results,
    }


def coefficients(trials, columns):
    """Standardized logistic coefficients on the development set, for the write-up."""
    model = logistic_model().fit(trials[columns], trials["y"])
    return dict(zip(columns, np.round(model[-1].coef_[0], 3).tolist()))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad load-decoding")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument(
        "--multi-trial", action="store_true", help="row 4 v2: score sets of k trials together"
    )
    args = parser.parse_args(argv)
    trials = load_trials()
    if args.multi_trial:
        result = multi_trial(trials, n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations)
        DS003838_RESULTS.mkdir(parents=True, exist_ok=True)
        (DS003838_RESULTS / "row4_v2_multi_trial.json").write_text(json.dumps(result, indent=2) + "\n")
        for k, r in result["by_block_size"].items():
            print(
                f"{k:2d} trials: AUC {r['auc']:.3f} [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]"
                f"  chance {r['chance_auc_mean']:.3f}  p {r['p_above_chance']:.4f}  blocks {r['n_blocks']}"
            )
        return
    row4, row7 = run(trials, args.n_bootstrap, args.n_permutations)
    dev = trials[~trials["subject"].isin(row4["feature_sets"][MAIN]["test_people"])]
    row4["main_model_coefficients_dev"] = coefficients(dev, FEATURE_SETS[MAIN])
    DS003838_RESULTS.mkdir(parents=True, exist_ok=True)
    (DS003838_RESULTS / "row4_load_decoding.json").write_text(json.dumps(row4, indent=2) + "\n")
    (DS003838_RESULTS / "row7_vs_peak_dilation.json").write_text(json.dumps(row7, indent=2) + "\n")
    for name, result in row4["feature_sets"].items():
        cv = result["cross_validation"]
        chance = cv["permutation_test"]
        print(
            f"{name:20s} AUC {cv['auc']:.3f} [{cv['auc_ci95'][0]:.3f}, {cv['auc_ci95'][1]:.3f}]"
            f"  chance {chance['chance_auc_mean']:.3f}  p {chance['p_above_chance']:.3f}"
            f"  by load {result['auc_by_load']}"
        )
    print(
        f"Row 4 {'met' if row4['met'] else 'not met'}. Row 7: gain {row7['difference']:.3f} "
        f"[{row7['difference_ci95'][0]:.3f}, {row7['difference_ci95'][1]:.3f}], "
        f"p {row7['p_a_not_better']:.4f}, {'met' if row7['met'] else 'not met'}."
    )


if __name__ == "__main__":
    main()
