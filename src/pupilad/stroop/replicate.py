"""Rubric row 1, Stroop: does the published pupil Stroop effect reappear with our pipeline?

Published result (Ziaka & Protopapas, accepted manuscript, Table 1, pupil size): the pupil is
larger for incongruent than neutral items after correcting for eye position, shown by the
condition x scanning interaction:

    SNI  F = 6.41, p = .011     STB  F = 6.61, p = .014
    SLR  F = 8.29, p = .006     DTB  F = 2.53, p = .120 (not significant)

They also report, in every task, a larger pupil in the experimental than the scanning
conditions (main effect of scanning, p < .001) and a linear decrease over the 12 blocks after
position correction (Table 3, block x scanning, linear term negative, p <= .023).

Their model is a mixed model, pupilmm ~ condition * scanning * block with random slopes per
person. Here each effect is a per-person difference, tested with a one-sample t-test across
people (a paired test of the same contrast):

    Stroop effect   (INC - SCANINC) - (CTR - SCANCTR), averaged over blocks
    scanning        mean(INC, CTR) - mean(SCANINC, SCANCTR), averaged over blocks
    time course     slope over blocks of mean(INC - SCANINC, CTR - SCANCTR), mm per block

Run on the authors' own table, the all-block test gives t^2 close to their F (STB 6.6 vs
6.61, SLR 8.3 vs 8.29, DTB 2.2 vs 2.53, SNI 10.3 vs 6.41), so it is the main analog. The
block-1 difference is also reported, because block is treatment-coded in their model.

Replicated means: same sign as published, and p < .05 where they found p < .05.
The same tests are also run on the authors' own block table (`all.txt`), which separates
"our cleaning changed the answer" from "our test differs from their model".
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pupilad.paths import STROOP_DERIVED, STROOP_RAW, STROOP_RESULTS
from pupilad.stroop.loaders import TASKS, read_authors_table

ALPHA = 0.05
MIN_BLOCKS = 6  # a person needs at least half the 12 blocks in every condition of a task
PUBLISHED = {
    # Table 1 (condition x scanning, scanning) and Table 3 (block x scanning, linear term).
    "stroop_effect": {
        "SNI": {"F": 6.41, "p": 0.011, "significant": True},
        "DTB": {"F": 2.53, "p": 0.120, "significant": False},
        "STB": {"F": 6.61, "p": 0.014, "significant": True},
        "SLR": {"F": 8.29, "p": 0.006, "significant": True},
    },
    "scanning": {
        "SNI": {"F": 13.86, "p": "< .001", "significant": True},
        "DTB": {"F": 56.41, "p": "< .001", "significant": True},
        "STB": {"F": 93.79, "p": "< .001", "significant": True},
        "SLR": {"F": 150.60, "p": "< .001", "significant": True},
    },
    "time_course": {
        "SNI": {"estimate": -0.03, "t": -2.26, "p": 0.023, "significant": True},
        "DTB": {"estimate": -0.14, "t": -5.97, "p": "< .001", "significant": True},
        "STB": {"estimate": -0.12, "t": -7.11, "p": "< .001", "significant": True},
        "SLR": {"estimate": -0.11, "t": -6.76, "p": "< .001", "significant": True},
    },
}
EXPECTED_SIGN = {"stroop_effect": 1, "scanning": 1, "time_course": -1}


def wide_cells(blocks):
    """One row per subject, task and block with the four conditions as columns (mm)."""
    wide = blocks.pivot_table(
        index=["subject", "task", "block"], columns="condition", values="pupil_mm"
    )
    return wide.reset_index()


def person_effects(wide):
    """Per-person Stroop, scanning and time-course effects for each task."""
    have = wide.dropna(subset=["INC", "CTR", "SCANINC", "SCANCTR"]).copy()
    have["adjusted_inc"] = have["INC"] - have["SCANINC"]
    have["adjusted_ctr"] = have["CTR"] - have["SCANCTR"]
    have["stroop"] = have["adjusted_inc"] - have["adjusted_ctr"]
    have["scanning"] = (have["INC"] + have["CTR"] - have["SCANINC"] - have["SCANCTR"]) / 2
    have["adjusted"] = (have["adjusted_inc"] + have["adjusted_ctr"]) / 2
    rows = []
    for (subject, task), person in have.groupby(["subject", "task"]):
        if len(person) < MIN_BLOCKS:
            continue
        first = person[person["block"] == person["block"].min()]
        rows.append(
            {
                "subject": subject,
                "task": task,
                "n_blocks": len(person),
                "stroop_effect": person["stroop"].mean(),
                "stroop_effect_block1": (
                    float(first["stroop"].iloc[0]) if first["block"].iloc[0] == 1 else np.nan
                ),
                "scanning": person["scanning"].mean(),
                "time_course": float(np.polyfit(person["block"], person["adjusted"], 1)[0]),
            }
        )
    return pd.DataFrame(rows)


def one_sample(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return {"n_people": int(len(values))}
    test = stats.ttest_1samp(values, 0.0)
    sem = values.std(ddof=1) / np.sqrt(len(values))
    half = stats.t.ppf(0.975, len(values) - 1) * sem
    return {
        "n_people": int(len(values)),
        "mean_mm": float(values.mean()),
        "ci95_mm": [float(values.mean() - half), float(values.mean() + half)],
        "cohens_dz": float(values.mean() / values.std(ddof=1)),
        "t": float(test.statistic),
        "p": float(test.pvalue),
    }


def replicated(effect, result, published):
    sign_ok = np.sign(result.get("mean_mm", np.nan)) == EXPECTED_SIGN[effect]
    if published["significant"]:
        return bool(sign_ok and result.get("p", 1.0) < ALPHA)
    return bool(result.get("p", 0.0) >= ALPHA or sign_ok)


def effect_tests(effects):
    out = {}
    for effect in ("stroop_effect", "scanning", "time_course"):
        out[effect] = {}
        for task in TASKS:
            person = effects[effects["task"] == task]
            if person.empty:
                out[effect][task] = {
                    "n_people": 0,
                    "replicated": None,
                    "note": "no person has all four conditions (DTB: INC_Cl_SR2.txt is not in "
                    "the OSF archive)",
                }
                continue
            result = one_sample(person[effect])
            if effect == "stroop_effect":
                result["block1"] = one_sample(person["stroop_effect_block1"])
            result["published"] = PUBLISHED[effect][task]
            result["replicated"] = replicated(effect, result, PUBLISHED[effect][task])
            out[effect][task] = result
    return out


def agreement(ours, theirs):
    """How close our block means are to the authors' (same people, task, condition, block)."""
    keys = ["subject", "task", "condition", "block"]
    merged = ours.merge(theirs[keys + ["pupilmm"]], on=keys).dropna(subset=["pupil_mm", "pupilmm"])
    out = {}
    for task, cells in merged.groupby("task"):
        difference = cells["pupil_mm"] - cells["pupilmm"]
        out[task] = {
            "n_cells": int(len(cells)),
            "pearson_r": float(np.corrcoef(cells["pupil_mm"], cells["pupilmm"])[0, 1]),
            "median_abs_difference_mm": float(difference.abs().median()),
            "mean_difference_mm": float(difference.mean()),
        }
    return out


def effect_agreement(ours, theirs):
    merged = ours.merge(theirs, on=["subject", "task"], suffixes=("_ours", "_theirs"))
    out = {}
    for task, people in merged.groupby("task"):
        out[task] = {
            effect: float(np.corrcoef(people[f"{effect}_ours"], people[f"{effect}_theirs"])[0, 1])
            for effect in ("stroop_effect", "scanning", "time_course")
        }
        out[task]["n_people"] = int(len(people))
    return out


def retention(blocks):
    """Share of samples inside the blocks that were valid before gap filling, by task."""
    weights = blocks["n_points"]
    out = {}
    for task, cells in blocks.assign(valid=blocks["valid_fraction"] * weights).groupby("task"):
        out[task] = float(cells["valid"].sum() / cells["n_points"].sum())
    return out


def run(raw_dir, derived_dir):
    ours = pd.read_csv(Path(derived_dir) / "block_means.csv")
    theirs = read_authors_table(raw_dir).rename(columns={"pupilmm": "pupil_mm"})
    our_effects = person_effects(wide_cells(ours))
    their_effects = person_effects(wide_cells(theirs))
    missing_path = Path(derived_dir) / "missing_files.txt"
    missing = (
        [line for line in missing_path.read_text().splitlines() if line]
        if missing_path.exists()
        else []
    )
    ours_tested = [
        value["replicated"]
        for tasks in effect_tests(our_effects).values()
        for value in tasks.values()
        if value["replicated"] is not None
    ]
    result = {
        "summary": {
            "effects_tested": len(ours_tested),
            "effects_replicated": int(sum(ours_tested)),
            "met": bool(ours_tested) and all(ours_tested),
        },
        "dataset": "Ziaka & Protopapas Stroop pupillometry, OSF fxgkd (EyeLink 1000 Plus, 1000 Hz)",
        "contrast": "incongruent vs neutral (row of Xs), each minus its letter-scanning baseline",
        "missing_raw_files": missing,
        "our_pipeline": effect_tests(our_effects),
        "authors_table": effect_tests(their_effects),
        "block_mean_agreement": agreement(ours, theirs.rename(columns={"pupil_mm": "pupilmm"})),
        "person_effect_agreement_r": effect_agreement(our_effects, their_effects),
        "valid_sample_share": retention(ours),
        "rule": (
            "replicated = same sign as published and p < .05 where published p < .05; "
            "one-sample t-test across people on per-person differences"
        ),
    }
    return result, our_effects, their_effects


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad stroop-replicate")
    parser.add_argument("--raw-dir", type=Path, default=STROOP_RAW)
    parser.add_argument("--derived-dir", type=Path, default=STROOP_DERIVED)
    parser.add_argument("--output-dir", type=Path, default=STROOP_RESULTS)
    args = parser.parse_args(argv)
    result, ours, theirs = run(args.raw_dir, args.derived_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "row1_stroop_replication.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    ours.to_csv(args.derived_dir / "person_effects_ours.csv", index=False)  # per person: local only
    theirs.to_csv(args.derived_dir / "person_effects_authors.csv", index=False)
    for effect, tasks in result["our_pipeline"].items():
        for task, value in tasks.items():
            print(effect, task, value.get("mean_mm"), value.get("p"), value.get("replicated"))


if __name__ == "__main__":
    main()
