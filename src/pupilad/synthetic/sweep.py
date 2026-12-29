"""Effect size x sample size sweep for the synthetic check (ELN rubric row 5).

A full synthetic cohort (120 Hz samples, cleaning, quality control) takes about 9 minutes and
1.8 GB per 80 people, too slow for hundreds of cohorts. This "fast mode" makes the same people as
`digit_span.generate` (same seed gives the same planted effects, recall and tracking quality) but
skips the samples: it draws each trial's end-of-sequence dilation and whether the trial survives
quality control directly, then runs the unchanged LC Effort Index and evaluation code.

The trial-level settings below were measured on the three full-pipeline cohorts in
results/synthetic_digit_span (d = 0, 0.8 and 2; 212 people who passed quality control, 31,071
kept trials). `validate` re-checks the fast mode against those cohorts.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pupilad.evaluation import evaluate
from pupilad.index.lcei import fit_reference, score
from pupilad.synthetic.digit_span import (
    CONTROL_END_MM,
    EFFECT_COV_MM2,
    EFFECT_MEAN_MM,
    GOOD_LOSS,
    GROUPS,
    LOADS,
    POOR_LOSS,
    POOR_TRACKING_SHARE,
    RECALL_SHARE,
    Settings,
    participant_row,
    trial_order,
)
from pupilad.synthetic.score import INDEX_FEATURES, POSITIVE_GROUP

# Measured on the full-pipeline cohorts (see module docstring).
# SD of a kept trial's end-of-sequence dilation around that person's mean for the same condition
# and load (mm). Lag-1 correlation between neighbouring trials was -0.05, so trials are drawn
# independently.
TRIAL_NOISE_SD_MM = {5: 0.406, 9: 0.446, 13: 0.471}
# Share of trials kept = a + b * (share of samples lost); the spread across people matched a
# binomial draw (0.044 vs 0.041 expected for 54 trials per load).
KEEP_INTERCEPT = {5: 0.9975, 9: 1.0170, 13: 1.0319}
KEEP_SLOPE = {5: -2.209, 9: -1.679, 13: -1.627}
# Every poor tracker (40-70% of samples lost) failed quality control and no good tracker did
# (28 and 0 of 240 people).

EFFECTS_D = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
SIZES_PER_GROUP = (40, 80, 160)
REPEATS = 20
TARGET_AUC = 0.95  # ELN rubric row 5
SWEEP_RESULTS = Path("results") / "synthetic_sweep"


def fast_cohort(settings, noise_seed=None, extra_mm=None):
    """Trial table (as lcei.ds003838_trials returns it) and answer key, without 120 Hz samples.

    The person-level draws follow digit_span.generate exactly, in the same order, so a given seed
    gives the same people as the full generator. Trial noise and quality control come from a
    separate random stream (`noise_seed`, default the cohort seed). `extra_mm` is an optional
    change (mm) for each person, added to their memorize-minus-listen effect: one value for every
    load, or one per load.
    """
    noise_seed = settings.seed if noise_seed is None else noise_seed
    rng = np.random.default_rng(settings.seed)
    n = settings.n_per_group * 2
    groups = np.array(GROUPS).repeat(settings.n_per_group)[rng.permutation(n)]
    trials, truth = [], []
    for number, group in enumerate(groups, start=1):
        subject = f"sub-S{number:03d}"
        person_rng = np.random.default_rng([settings.seed, number])
        participant_row(subject, person_rng)
        # Same draws, in the same order, as the start of digit_span.make_person.
        effects = person_rng.multivariate_normal(EFFECT_MEAN_MM, EFFECT_COV_MM2)
        planted = settings.planted_mm if group == POSITIVE_GROUP else 0.0
        effects = dict(zip(LOADS, effects))
        effects[settings.planted_load] += planted
        if extra_mm is not None:
            extra = np.broadcast_to(extra_mm[number - 1], len(LOADS))
            effects = {load: value + e for (load, value), e in zip(effects.items(), extra)}
        recall_offset = person_rng.normal(0, 0.5)
        poor = person_rng.random() < POOR_TRACKING_SHARE
        loss_share = person_rng.uniform(*(POOR_LOSS if poor else GOOD_LOSS))
        truth.append(
            {
                "participant_id": subject,
                "group": group,
                "planted_extra_mm_at_load_5": round(planted, 4),
                **{f"true_mem_minus_ctrl_end_{load}": round(float(effects[load]), 4) for load in LOADS},
                "poor_tracking": bool(poor),
                "target_sample_loss": round(float(loss_share), 3),
            }
        )
        order = trial_order(person_rng)
        recalled = []
        for condition, load in order:
            if condition == "memory":
                p = np.clip(RECALL_SHARE[load] + 0.1 * recall_offset, 0.02, 1.0)
                recalled.append(int(person_rng.binomial(load, p)))
                person_rng.integers(0, 10, load)  # the digit sequence, drawn to keep the order
            else:
                recalled.append(None)
        if poor:
            continue  # fails quality control, as in the full pipeline
        noise_rng = np.random.default_rng([noise_seed, number, 1])
        for trial, ((condition, load), n_recalled) in enumerate(zip(order, recalled), start=1):
            keep = np.clip(KEEP_INTERCEPT[load] + KEEP_SLOPE[load] * loss_share, 0, 1)
            if noise_rng.random() >= keep:
                continue
            memory = condition == "memory"
            mean = CONTROL_END_MM[load] + (effects[load] if memory else 0.0)
            trials.append(
                {
                    "subject": subject,
                    "trial": trial,
                    "task": "digit_span",
                    "condition": "memorize" if memory else "listen",
                    "load": load,
                    "response": mean + noise_rng.normal(0, TRIAL_NOISE_SD_MM[load]),
                    "correct": n_recalled / load if memory else np.nan,
                }
            )
    return pd.DataFrame(trials), pd.DataFrame(truth).set_index("participant_id")


def lcei_scores(trials):
    """In-sample LC Effort Index features, as `pupilad lcei` writes for a cohort."""
    return score(trials, fit_reference(trials))


def score_table(scores, truth, n_bootstrap=0, n_permutations=0):
    table = scores[INDEX_FEATURES].join(truth["group"], how="inner").dropna()
    y = (table["group"] == POSITIVE_GROUP).astype(int)
    result, _ = evaluate(
        table[INDEX_FEATURES], y, table.index, n_bootstrap=n_bootstrap, n_permutations=n_permutations
    )
    return table, y, result


def run_one(job):
    effect_d, n_per_group, repeat, seed = job
    settings = Settings(n_per_group=n_per_group, effect_d=effect_d, seed=seed)
    trials, truth = fast_cohort(settings)
    table, y, result = score_table(lcei_scores(trials), truth)
    return {
        "effect_d": effect_d,
        "planted_mm": round(settings.planted_mm, 4),
        "n_per_group": n_per_group,
        "repeat": repeat,
        "seed": seed,
        "n_scored": len(table),
        "n_development": result["n_people"]["development"],
        "cv_auc": result["cross_validation"]["auc"],
        # Secondary: the planted feature alone, no model fitting, all scored people.
        "low_load_effort_auc": roc_auc_score(y, table["digit_span_low_load_effort"]),
    }


def jobs(effects=EFFECTS_D, sizes=SIZES_PER_GROUP, repeats=REPEATS, first_seed=1000):
    out = []
    for i, (d, n, r) in enumerate((d, n, r) for d in effects for n in sizes for r in range(repeats)):
        out.append((d, n, r, first_seed + i))
    return out


def summarise(runs):
    rows = []
    for (d, n), g in runs.groupby(["effect_d", "n_per_group"]):
        null = runs[(runs["effect_d"] == 0) & (runs["n_per_group"] == n)]["cv_auc"]
        rows.append(
            {
                "effect_d": d,
                "planted_mm": g["planted_mm"].iloc[0],
                "n_per_group": n,
                "repeats": len(g),
                "cv_auc_median": g["cv_auc"].median(),
                "cv_auc_2_5": g["cv_auc"].quantile(0.025),
                "cv_auc_97_5": g["cv_auc"].quantile(0.975),
                "share_reaching_target": (g["cv_auc"] >= TARGET_AUC).mean(),
                # Share of repeats above the 95th percentile of the d = 0 repeats at this size.
                "share_above_null_95": (g["cv_auc"] > null.quantile(0.95)).mean()
                if len(null)
                else np.nan,
                "low_load_effort_auc_median": g["low_load_effort_auc"].median(),
            }
        )
    return pd.DataFrame(rows)


def run_sweep(out=SWEEP_RESULTS, workers=8, **grid):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    job_list = jobs(**grid)
    with ProcessPoolExecutor(workers) as pool:
        runs = pd.DataFrame(list(pool.map(run_one, job_list, chunksize=4)))
    runs = runs.sort_values(["effect_d", "n_per_group", "repeat"]).reset_index(drop=True)
    runs.to_csv(out / "runs.csv", index=False, float_format="%.4f")
    summary = summarise(runs)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.3f")
    return runs, summary


def validate(cohorts, noise_repeats=20):
    """Fast mode against full-pipeline cohorts: same people, same answer key, similar AUC."""
    report = []
    for cohort in map(Path, cohorts):
        settings = Settings(**{
            k: v
            for k, v in json.loads((cohort / "generator_settings.json").read_text()).items()
            if k in asdict(Settings())
        })
        full_truth = pd.read_csv(cohort / "ground_truth.tsv", sep="\t", index_col="participant_id")
        trials, truth = fast_cohort(settings)
        same_people = truth.astype(str).equals(full_truth[truth.columns].astype(str))
        full_scores = pd.read_csv(
            cohort / "results" / "lcei" / "reference_in_sample_scores.csv", index_col=0
        )
        _, _, full = score_table(full_scores, full_truth)
        full_kept = pd.read_csv(cohort / "derived" / "kept_trials.csv")
        fast_aucs = []
        for k in range(noise_repeats):
            trials, truth = fast_cohort(settings, noise_seed=settings.seed * 1000 + k)
            _, _, result = score_table(lcei_scores(trials), truth)
            fast_aucs.append(result["cross_validation"]["auc"])
        full_auc = full["cross_validation"]["auc"]
        report.append(
            {
                "cohort": cohort.name,
                "effect_d": settings.effect_d,
                "same_people_and_answer_key": bool(same_people),
                "people_scored_full": int(full_kept["subject"].nunique()),
                "people_scored_fast": int(trials["subject"].nunique()),
                "kept_trials_per_person_full": round(len(full_kept) / full_kept["subject"].nunique(), 1),
                "kept_trials_per_person_fast": round(len(trials) / trials["subject"].nunique(), 1),
                "full_pipeline_cv_auc": round(full_auc, 3),
                "fast_mode_cv_auc_median": round(float(np.median(fast_aucs)), 3),
                "fast_mode_cv_auc_range": [round(min(fast_aucs), 3), round(max(fast_aucs), 3)],
                "full_auc_percentile_in_fast": round(float(np.mean(np.array(fast_aucs) <= full_auc)), 2),
            }
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad synthetic-sweep")
    parser.add_argument("--out", type=Path, default=SWEEP_RESULTS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--validate", nargs="+", type=Path, help="full-pipeline cohort folders")
    args = parser.parse_args(argv)
    if args.validate:
        report = validate(args.validate)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "fast_mode_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return
    _, summary = run_sweep(args.out, args.workers, repeats=args.repeats)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
