"""SIMULATED check of the combined pipeline: 500 made-up people, 400 training and 100 test.

It shows the code finds a planted pupil response and reports about 0.5 when there is none. It says
nothing about real people. Rules: docs/analysis_plan_combined.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.combined.features import keep_good_people
from pupilad.combined.model import DATASETS, SET_SIZES, cross_validate, split_people, score_locked_test
from pupilad.combined.sources import table_row
from pupilad.paths import COMBINED_RESULTS

PEOPLE_PER_DATASET, TRIALS, SHARE_HARDER, POINTS = 100, 60, 0.3, 40
# Made-up sizes, not estimates: trial noise 0.10 mm; planted extra response 0.05 mm at its peak.
NOISE_MM, PLANTED_MM = 0.10, 0.05


def made_up_tables(planted_mm, seed=0, people=PEOPLE_PER_DATASET, trials=TRIALS):
    rng = np.random.default_rng(seed)
    time = np.linspace(0, 1, POINTS)
    shape = np.sin(np.pi * time**0.7) ** 2  # a smooth bump
    rows = []
    for dataset in DATASETS:
        for person in range(people):
            scale = rng.uniform(0.5, 100)  # every person in different units
            harder = rng.permutation(np.arange(trials) < SHARE_HARDER * trials)
            # Random walks scaled to the noise level look like slow pupil drift.
            noise = rng.normal(size=(trials, POINTS)).cumsum(axis=1)
            noise *= NOISE_MM / np.sqrt(POINTS / 2)
            for trial in range(trials):
                course = noise[trial] + (0.05 + planted_mm * harder[trial]) * shape
                rows.append(
                    table_row(dataset, f"made-up-{person}", "none", trial, harder[trial],
                              rng.random() > 0.1, scale * course)
                )
    return pd.DataFrame(rows)


def check(planted_mm, seed=0):
    trials = keep_good_people(made_up_tables(planted_mm, seed))
    in_test = trials["person"].isin(split_people(trials))
    train, test = trials[~in_test].reset_index(drop=True), trials[in_test].reset_index(drop=True)
    cv = cross_validate(train, n_bootstrap=0, n_shuffles=0)["by_set_size"]
    held_out = score_locked_test(train, test, n_bootstrap=200)
    return {
        "planted_mm": planted_mm,
        "people": {"train": train["person"].nunique(), "test": test["person"].nunique()},
        "auc": {
            str(k): {
                "cross_validation": cv[str(k)]["mean_auc"],
                "test": held_out[str(k)]["mean_auc"],
                "test_ci95": held_out[str(k)]["mean_auc_ci95"],
            }
            for k in SET_SIZES
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad combined-simulated")
    parser.add_argument("--output", type=Path, default=COMBINED_RESULTS)
    args = parser.parse_args(argv)
    result = {
        "SIMULATED": "made-up people; checks the code, says nothing about real people",
        "planted": check(PLANTED_MM),
        "nothing_planted": check(0.0),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2) + "\n"
    (args.output / "simulated_check.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
