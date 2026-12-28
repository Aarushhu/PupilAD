"""Rubric row 9: does the result hold at a webcam's sampling rate (30 Hz)?

The 30 Hz data come from the same recordings: `pupilad preprocess --input-rate-hz 30` keeps
every 4th sample of each eye and runs the unchanged pipeline. Target: AUC drop <= 0.05.

The main comparison holds everything else fixed:
- the people who pass quality control at 120 Hz (all of them also pass at 30 Hz);
- trials kept at both rates;
- the same pinned test people left out, the same folds and trial sets.

The drop is AUC(120 Hz) - AUC(30 Hz), with a paired bootstrap over people. Each rate on its own
quality control is reported as a secondary result.

Row 6 at 30 Hz uses the same people and the same random draws of simulated patients
(`pupilad simulated-mci --subjects-from <120 Hz quality.csv>`), so each draw is paired.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.ds003838.load_decoding import FEATURE_SETS, MAIN, POSITIVE, V2_BLOCK_SIZE, trial_blocks
from pupilad.ds003838.split import pinned_split
from pupilad.evaluation import (
    auc_with_ci,
    cross_validated_scores,
    logistic_model,
    paired_auc_difference,
)
from pupilad.paths import RESULTS_DIR

ROW9_MAX_DROP = 0.05  # ELN rubric row 9


def load(path, people=None):
    trials = pd.read_csv(path).sort_values(["subject", "trial"]).reset_index(drop=True)
    trials["y"] = (trials["condition"] == POSITIVE).astype(int)
    return trials if people is None else trials[trials["subject"].isin(people)]


def dev_scores(trials, seed=0):
    development, _ = pinned_split(trials["subject"])
    dev = trials[trials["subject"].isin(development)].reset_index(drop=True)
    X = dev[FEATURE_SETS[MAIN]].to_numpy(float)
    scores = cross_validated_scores(logistic_model(), X, dev["y"].to_numpy(), dev["subject"].to_numpy(), seed=seed)
    return dev, scores


def compare_row4(fast, slow, people, n_bootstrap=2000, seed=0):
    keys = ["subject", "trial"]
    a, b = load(fast, people), load(slow, people)
    both = a[keys].merge(b[keys], on=keys)
    a = a.merge(both, on=keys).sort_values(keys).reset_index(drop=True)
    b = b.merge(both, on=keys).sort_values(keys).reset_index(drop=True)
    assert (a[keys].to_numpy() == b[keys].to_numpy()).all() and (a["y"] == b["y"]).all()
    dev_a, scores_a = dev_scores(a, seed)
    dev_b, scores_b = dev_scores(b, seed)
    y, groups = dev_a["y"].to_numpy(), dev_a["subject"].to_numpy()
    out = {"n_people": int(a["subject"].nunique()), "n_trials_kept_at_both_rates": int(len(a))}
    for k in (1, V2_BLOCK_SIZE):
        by, bs_a, bg = trial_blocks(y, scores_a, groups, k, seed)
        _, bs_b, _ = trial_blocks(y, scores_b, groups, k, seed)
        drop = paired_auc_difference(by, bs_a, bs_b, bg, n_bootstrap, seed)
        out[f"trials_{k}"] = {
            "auc_120hz": drop["auc_a"],
            "auc_30hz": drop["auc_b"],
            "drop": drop["difference"],
            "drop_ci95": drop["difference_ci95"],
            "met": bool(drop["difference"] <= ROW9_MAX_DROP),
        }
    return out


def own_quality_control(path, n_bootstrap=2000, seed=0):
    trials = load(path)
    dev, scores = dev_scores(trials, seed)
    result = {"n_people": int(trials["subject"].nunique()), "n_trials": int(len(trials))}
    for k in (1, V2_BLOCK_SIZE):
        by, bs, bg = trial_blocks(dev["y"].to_numpy(), scores, dev["subject"].to_numpy(), k, seed)
        result[f"trials_{k}"] = auc_with_ci(by, bs, bg, n_bootstrap, seed)
    return result


def compare_row6(fast_runs, slow_runs):
    a, b = pd.read_csv(fast_runs), pd.read_csv(slow_runs)
    merged = a.merge(b, on=["profile", "scale", "repeat", "seed"], suffixes=("_120hz", "_30hz"))
    rows = []
    for (profile, scale), g in merged.groupby(["profile", "scale"]):
        drop = g["lcei_auc_120hz"] - g["lcei_auc_30hz"]
        rows.append(
            {
                "profile": profile,
                "scale": scale,
                "draws": len(g),
                "auc_120hz_median": float(g["lcei_auc_120hz"].median()),
                "auc_30hz_median": float(g["lcei_auc_30hz"].median()),
                "drop_median": float(drop.median()),
                "drop_2_5": float(drop.quantile(0.025)),
                "drop_97_5": float(drop.quantile(0.975)),
                "met": bool(drop.median() <= ROW9_MAX_DROP),
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad sampling-rate")
    parser.add_argument("--derived-120hz", type=Path, required=True)
    parser.add_argument("--derived-30hz", type=Path, required=True)
    parser.add_argument("--row6-120hz", type=Path, help="simulated_mci/runs.csv at 120 Hz")
    parser.add_argument("--row6-30hz", type=Path, help="simulated_mci/runs.csv at 30 Hz")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "row9_sampling_rate.json")
    args = parser.parse_args(argv)
    quality = pd.read_csv(args.derived_120hz / "quality.csv")
    people = sorted(quality.loc[quality["included"], "subject"])
    fast = args.derived_120hz / "pupil_features_by_trial.csv"
    slow = args.derived_30hz / "pupil_features_by_trial.csv"
    quality_30 = pd.read_csv(args.derived_30hz / "quality.csv")
    result = {
        "row": 9,
        "target": f"AUC drop <= {ROW9_MAX_DROP} at 30 Hz",
        "quality_control": {
            "included_120hz": int(quality["included"].sum()),
            "included_30hz": int(quality_30["included"].sum()),
            "kept_trials_120hz": int(quality["n_kept"].sum()),
            "kept_trials_30hz": int(quality_30["n_kept"].sum()),
        },
        "row4_same_people_same_trials": compare_row4(fast, slow, people),
        "row4_each_rate_own_quality_control": {
            "120hz": own_quality_control(fast),
            "30hz": own_quality_control(slow),
        },
    }
    if args.row6_120hz and args.row6_30hz:
        result["row6_same_people_same_draws"] = compare_row6(args.row6_120hz, args.row6_30hz)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
