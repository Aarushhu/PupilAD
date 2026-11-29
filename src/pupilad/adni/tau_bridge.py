import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from pupilad.adni.figures import plot_correlation_matrix, plot_forest, plot_score_scatter
from pupilad.adni.loaders import (
    COGNITIVE_SCORES,
    MATCH_WINDOW_DAYS,
    build_matched_table,
    load_c2n_ptau217_ratio,
    load_fujirebio_ptau217,
)
from pupilad.paths import ADNI_DERIVED, ADNI_TAU_RESULTS
from pupilad.stats import holm_adjust, partial_spearman_effect, spearman_effect

ALPHA = 0.05
MIN_PAIRS = 30


def scores_with_enough_pairs(rows):
    return [
        score
        for score in COGNITIVE_SCORES
        if (rows["ptau217"].notna() & rows[score].notna()).sum() >= MIN_PAIRS
    ]


def expected_sign(score):
    return 1 if COGNITIVE_SCORES[score][3] == "higher" else -1


def with_holm(results):
    adjusted = holm_adjust([results[score]["p"] for score in results])
    for score, p_holm in zip(results, adjusted):
        results[score]["p_holm"] = float(p_holm)
        results[score]["significant_holm"] = bool(p_holm < ALPHA)
        results[score]["direction_as_expected"] = bool(
            np.sign(results[score]["rho"]) == expected_sign(score)
        )
    return results


def correlate_scores(table, subset=None):
    rows = table if subset is None else table[subset]
    return with_holm(
        {
            score: spearman_effect(rows["ptau217"], rows[score])
            for score in scores_with_enough_pairs(rows)
        }
    )


def correlate_scores_adjusted_for_age(table):
    return with_holm(
        {
            score: partial_spearman_effect(table["ptau217"], table[score], table["age"])
            for score in COGNITIVE_SCORES
        }
    )


def correlation_matrix(table):
    columns = ["ptau217", *COGNITIVE_SCORES]
    return table[columns].corr(method="spearman", min_periods=30)


def sample_description(table):
    return {
        "n_participants_with_ptau217": int(len(table)),
        "n_matched_per_score": {
            score: int(table[score].notna().sum()) for score in COGNITIVE_SCORES
        },
        "diagnosis_counts": table["diagnosis"].value_counts().to_dict(),
        "age_median": round(float(table["age"].median()), 1),
        "age_range": [round(float(table["age"].min()), 1), round(float(table["age"].max()), 1)],
        "ptau217_median": round(float(table["ptau217"].median()), 3),
        "ptau217_iqr": [round(float(v), 3) for v in table["ptau217"].quantile([0.25, 0.75])],
        "draw_years": [int(table["date"].dt.year.min()), int(table["date"].dt.year.max())],
    }


def checkpoint(primary, matrix_path, figure_paths):
    significant = [score for score, result in primary.items() if result["significant_holm"]]
    return {
        "correlation_matrix_computed": matrix_path.exists(),
        "scores_significant_after_holm": significant,
        "at_least_one_significant": bool(significant),
        "plots_saved": all(path.exists() for path in figure_paths),
    }


def run(window_days=MATCH_WINDOW_DAYS):
    ADNI_DERIVED.mkdir(parents=True, exist_ok=True)
    ADNI_TAU_RESULTS.mkdir(parents=True, exist_ok=True)

    table = build_matched_table(load_fujirebio_ptau217(), window_days=window_days)
    table.to_csv(ADNI_DERIVED / "ptau217_cognition_matched.csv")
    c2n_table = build_matched_table(load_c2n_ptau217_ratio(), window_days=window_days)

    primary = correlate_scores(table)
    age_adjusted = correlate_scores_adjusted_for_age(table)
    cognitively_normal = correlate_scores(table, table["diagnosis"] == "CN")
    c2n_ratio = correlate_scores(c2n_table)

    matrix = correlation_matrix(table)
    matrix_path = ADNI_TAU_RESULTS / "correlation_matrix.csv"
    matrix.round(3).to_csv(matrix_path)

    figure_paths = [
        plot_correlation_matrix(matrix, ADNI_TAU_RESULTS / "fig1_correlation_matrix.png"),
        plot_forest(
            {
                "All participants": primary,
                "Adjusted for age": age_adjusted,
                "Cognitively normal only": cognitively_normal,
            },
            ADNI_TAU_RESULTS / "fig2_forest.png",
        ),
        plot_score_scatter(table, primary, ADNI_TAU_RESULTS / "fig3_scatter.png"),
    ]

    output = {
        "ptau217_assay": "Fujirebio Lumipulse plasma pTau217 (pT217_F, pg/mL), first draw per participant",
        "match_window_days": window_days,
        "correlation": "Spearman rho, 95% percentile bootstrap CI (10,000 resamples), Holm across 8 scores",
        "sample": sample_description(table),
        "primary": primary,
        "sensitivity_age_adjusted": age_adjusted,
        "sensitivity_cognitively_normal_only": cognitively_normal,
        "secondary_c2n_ratio": {
            "assay": "C2N PrecivityAD2 pT217/npT217 ratio (%), LOD/contaminated/QNS samples excluded",
            "n_participants": int(len(c2n_table)),
            "results": c2n_ratio,
        },
        "checkpoint": checkpoint(primary, matrix_path, figure_paths),
    }
    (ADNI_TAU_RESULTS / "stats.json").write_text(json.dumps(output, indent=2))
    return output


def print_summary(output):
    print(f"participants with pTau217: {output['sample']['n_participants_with_ptau217']}")
    for label in ("primary", "sensitivity_age_adjusted", "sensitivity_cognitively_normal_only"):
        print(f"\n{label}")
        for score, result in output[label].items():
            low, high = result["rho_ci95"]
            print(
                f"  {score:<20} n={result['n']:<5} rho={result['rho']:+.3f} "
                f"[{low:+.3f}, {high:+.3f}] p_holm={result['p_holm']:.2g}"
            )
    print(f"\ncheckpoint: {output['checkpoint']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad tau-bridge")
    parser.add_argument("--window-days", type=int, default=MATCH_WINDOW_DAYS)
    args = parser.parse_args(argv)
    print_summary(run(args.window_days))


if __name__ == "__main__":
    main()
