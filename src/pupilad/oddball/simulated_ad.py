"""Rubric row 6 on a second task: a simulated Alzheimer's profile planted in real oddball data.

Source of the planted change: David et al. (2025), Brain Communications,
doi:10.1093/braincomms/fcaf236. In an auditory oddball, 37 AD patients had smaller pupil
dilation responses than 29 controls: group main effect F(1,64) = 3.61, p = .06,
partial eta^2 = 0.05, so d = 2 x sqrt(0.05 / 0.95) = 0.46 across all trial types.

Method, mirroring the digit span row 6 (`pupilad.ds003838.simulated_mci`):
- People: the older adults of the Kim et al. oddball (pre session) who pass quality control.
  AD patients are older, so the controls are older adults too.
- Each draw labels a random half "patients" and lowers every active-task tone response of
  theirs by d x the between-person SD of that tone's mean response. That is the published
  change, at scales 0 (null), 1, 2, 3 and 4.
- Detection: logistic regression on each person's 6 mean responses (passive and active x
  3 tone types). Shared evaluation: locked 80/20 split by person, grouped 5-fold
  cross-validation on the 80%. 50 draws per scale.
- Also reported: the active target response alone (type 2, the likely target).
- Conservative variant: David et al. tested only an active oddball. If AD lowers every pupil
  response, the passive responses can't serve as each person's own reference. The
  "all_tones" variant lowers all 6 responses. It was added after the first run showed that
  the active-only plant gives the model that reference.

Target (ELN rubric row 6): AUC >= 0.85.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.evaluation import evaluate
from pupilad.oddball.replicate import person_means
from pupilad.paths import ODDBALL_DERIVED, ODDBALL_RESULTS

DAVID_2025_D = 2 * np.sqrt(0.05 / 0.95)  # partial eta^2 0.05 -> d, about 0.46
SCALES = (0.0, 1.0, 2.0, 3.0, 4.0)
N_DRAWS = 50
FIRST_SEED = 7000
TARGET_AUC = 0.85  # ELN rubric row 6
FEATURES = [
    (task, stimulus)
    for task in ("passive", "active")
    for stimulus in ("standard", "rare_2", "rare_3")
]
TARGET_FEATURE = ("active", "rare_2")


def person_table(means):
    """One row per older adult with their 6 mean responses (% of baseline)."""
    older = means[means["group"] == "older"]
    table = (
        older.groupby(["subject", "task", "stimulus"])["pdr_pct"]
        .mean()
        .unstack(["task", "stimulus"])
    )
    return table[FEATURES].dropna()


def plant(table, patients, scale, tasks=("active",)):
    """Lower the patients' responses in `tasks` by scale x d x that column's SD."""
    planted = table.copy()
    for task, stimulus in FEATURES:
        if task not in tasks:
            continue
        drop = scale * DAVID_2025_D * table[(task, stimulus)].std(ddof=1)
        planted.loc[patients, (task, stimulus)] -= drop
    return planted


def one_draw(table, scale, seed):
    rng = np.random.default_rng(seed)
    people = table.index.to_numpy()
    patients = rng.permutation(people)[: len(people) // 2]
    y = np.isin(people, patients).astype(int)
    row = {"scale": scale, "seed": seed}
    variants = (
        ("all_6", plant(table, patients, scale), FEATURES),
        ("target_only", plant(table, patients, scale), [TARGET_FEATURE]),
        ("all_tones", plant(table, patients, scale, ("active", "passive")), FEATURES),
    )
    for name, planted, columns in variants:
        result, _ = evaluate(
            planted[columns].to_numpy(), y, people, n_bootstrap=0, n_permutations=0
        )
        row[f"auc_{name}"] = result["cross_validation"]["auc"]
    return row


def run(means, n_draws=N_DRAWS):
    table = person_table(means)
    runs = pd.DataFrame(
        [one_draw(table, scale, FIRST_SEED + index) for scale in SCALES for index in range(n_draws)]
    )
    summary = {}
    for scale, group in runs.groupby("scale"):
        summary[str(scale)] = {
            name: {
                "median_auc": float(group[f"auc_{name}"].median()),
                "p5": float(group[f"auc_{name}"].quantile(0.05)),
                "p95": float(group[f"auc_{name}"].quantile(0.95)),
                "share_reaching_target": float((group[f"auc_{name}"] >= TARGET_AUC).mean()),
            }
            for name in ("all_6", "target_only", "all_tones")
        }
    return {
        "row": 6,
        "profile": "Alzheimer's disease, David et al. (2025): smaller oddball pupil responses",
        "planted_d_per_scale_1": float(DAVID_2025_D),
        "n_people": int(len(table)),
        "n_draws_per_scale": n_draws,
        "target_auc": TARGET_AUC,
        "met_at_published_size": summary["1.0"]["all_6"]["median_auc"] >= TARGET_AUC,
        "variants": {
            "all_6": "drop in active responses only; all 6 responses as features",
            "target_only": "drop in active responses only; active target response as the feature",
            "all_tones": "drop in all 6 responses (conservative); all 6 as features",
        },
        "by_scale": summary,
    }, runs


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad oddball-simulated-ad")
    parser.add_argument("--derived-dir", type=Path, default=ODDBALL_DERIVED)
    parser.add_argument("--output-dir", type=Path, default=ODDBALL_RESULTS)
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    args = parser.parse_args(argv)
    trials = pd.read_csv(args.derived_dir / "trials.csv")
    result, runs = run(person_means(trials), args.draws)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "row6_simulated_ad.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    runs.to_csv(args.output_dir / "row6_simulated_ad_runs.csv", index=False)
    print(json.dumps(result["by_scale"], indent=1))


if __name__ == "__main__":
    main()
