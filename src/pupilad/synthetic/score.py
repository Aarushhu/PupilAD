"""Score a synthetic cohort against its answer key (ELN rubric row 5).

This is the only step that reads `ground_truth.tsv`. Everything before it (cleaning, quality
control, features, LC Effort Index) runs without the group labels. The model and its inputs
were fixed before any synthetic results were seen: logistic regression on the four LC Effort
Index features, evaluated with the shared code in `pupilad.evaluation`.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from pupilad.evaluation import evaluate

INDEX_FEATURES = [
    "digit_span_low_load_effort",
    "digit_span_load_slope",
    "digit_span_capacity_point",
    "digit_span_efficiency",
]
POSITIVE_GROUP = "planted"


def score_cohort(cohort):
    cohort = Path(cohort)
    truth = pd.read_csv(cohort / "ground_truth.tsv", sep="\t", index_col="participant_id")
    settings = json.loads((cohort / "generator_settings.json").read_text())
    scores = pd.read_csv(
        cohort / "results" / "lcei" / "reference_in_sample_scores.csv", index_col=0
    )
    table = scores[INDEX_FEATURES].join(truth["group"], how="inner").dropna()
    y = (table["group"] == POSITIVE_GROUP).astype(int)
    result, _ = evaluate(table[INDEX_FEATURES], y, table.index)
    excluded = truth.index.difference(table.index)
    summary = {
        "cohort": cohort.name,
        "effect_d": settings["effect_d"],
        "planted_mm": settings["planted_mm"],
        "seed": settings["seed"],
        "features": INDEX_FEATURES,
        "model": "logistic regression (standardized features)",
        "n_generated": int(len(truth)),
        "n_scored": int(len(table)),
        "excluded_by_quality_control": {
            "n": int(len(excluded)),
            "by_group": truth.loc[excluded, "group"].value_counts().to_dict(),
            "poor_tracking": int(truth.loc[excluded, "poor_tracking"].sum()),
        },
        **result,
    }
    output = cohort / "results" / "row5_synthetic_verification.json"
    output.write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad synthetic-score")
    parser.add_argument("cohorts", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for cohort in args.cohorts:
        s = score_cohort(cohort)
        cv = s["cross_validation"]
        chance = cv["permutation_test"]
        print(
            f"{s['cohort']}: d = {s['effect_d']}, {s['n_scored']} of {s['n_generated']} scored, "
            f"cross-validated AUC {cv['auc']:.2f} [{cv['auc_ci95'][0]:.2f}, {cv['auc_ci95'][1]:.2f}], "
            f"chance {chance['chance_auc_mean']:.2f} "
            f"[{chance['chance_auc_2_5_to_97_5'][0]:.2f}, {chance['chance_auc_2_5_to_97_5'][1]:.2f}], "
            f"p = {chance['p_above_chance']:.3f}"
        )


if __name__ == "__main__":
    main()
