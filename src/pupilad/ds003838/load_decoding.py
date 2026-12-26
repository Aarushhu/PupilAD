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
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pupilad.evaluation import cross_validated_scores, evaluate, logistic_model, paired_auc_difference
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
            trials[columns], y, groups, n_bootstrap=n_bootstrap, n_permutations=n_permutations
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


def coefficients(trials, columns):
    """Standardized logistic coefficients on the development set, for the write-up."""
    model = logistic_model().fit(trials[columns], trials["y"])
    return dict(zip(columns, np.round(model[-1].coef_[0], 3).tolist()))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad load-decoding")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-permutations", type=int, default=200)
    args = parser.parse_args(argv)
    trials = load_trials()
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
