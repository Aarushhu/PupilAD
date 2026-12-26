"""Rubric row 1, oddball: do the published pupil effects reappear with our pipeline?

Published results (Kim et al., bioRxiv 2025, Results, mixed ANOVAs on pupil responses):
- Active task, stimulus: F(2,248) = 38.62, p < .001. The classic oddball effect is that rare
  tones dilate the pupil more than the standard tone.
- Active task, age: F(1,124) = 6.10, p = .015; older adults smaller for the standard and the
  distractor (Fs > 4.54, ps < .035) but not for the target (F = 2.47, p = .119).
- Passive task, threat of shock: F(1,122) = 4.41, p = .038; threat increased responses.
- Passive task, stimulus: F(2,244) = 2.59, p = .084 (not significant).

The tests here are simple per-person analogs of those effects, not the same ANOVA:
paired t-tests across people for within-person effects, Welch t-tests for age.
Responses are percent change from the 500 ms pre-tone baseline, averaged per person over
runs and threat conditions unless the test is about threat.

Which rare tone is the target is not in the files. As a hint, the target should gain the most
from being task-relevant (active minus passive), and should show no age difference.

Row 1 counts as met for oddball if (1) both rare tones beat the standard in the active task,
(2) threat raises passive responses, and (3) young adults beat older adults on the standard
in the active task, each with p < .05.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pupilad.paths import ODDBALL_DERIVED, ODDBALL_RESULTS

ALPHA = 0.05
MIN_KEPT_SHARE = 0.5  # a person's task is used if at least half of its tones were kept
MIN_TRIALS_PER_CELL = 5  # and every stimulus has at least 5 kept tones
RARE = ("rare_2", "rare_3")
PUBLISHED = {
    "active_stimulus": {"F": 38.62, "df": [2, 248], "p": "< .001"},
    "active_age": {"F": 6.10, "df": [1, 124], "p": 0.015},
    "active_age_standard_and_distractor": {"F": "> 4.54", "p": "< .035"},
    "active_age_target": {"F": 2.47, "p": 0.119},
    "passive_threat": {"F": 4.41, "df": [1, 122], "p": 0.038, "direction": "threat larger"},
    "passive_stimulus": {"F": 2.59, "df": [2, 244], "p": 0.084},
}


def included_people(trials):
    """(subject, task) pairs that pass the quality rule."""
    share = trials.groupby(["subject", "task"])["kept"].mean()
    counts = (
        trials[trials["kept"]].groupby(["subject", "task", "stimulus"]).size().unstack(fill_value=0)
    )
    enough = (counts.reindex(columns=["standard", *RARE], fill_value=0) >= MIN_TRIALS_PER_CELL).all(
        axis=1
    )
    good = (share >= MIN_KEPT_SHARE) & enough.reindex(share.index, fill_value=False)
    return set(good[good].index)


def person_means(trials, measure="pdr_pct"):
    keep = included_people(trials)
    kept = trials[trials["kept"]]
    kept = kept[[pair in keep for pair in zip(kept["subject"], kept["task"])]]
    return (
        kept.groupby(["group", "subject", "task", "threat", "stimulus"])[measure]
        .mean()
        .reset_index()
    )


def paired(a, b):
    """Mean of a - b across people with both, and the paired t-test."""
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    difference = joined["a"] - joined["b"]
    if len(difference) < 3:
        return {"n_people": int(len(difference))}
    test = stats.ttest_1samp(difference, 0.0)
    return {
        "n_people": int(len(difference)),
        "mean_difference_pct": float(difference.mean()),
        "cohens_dz": float(difference.mean() / difference.std(ddof=1)),
        "t": float(test.statistic),
        "p": float(test.pvalue),
    }


def welch(young, older):
    young, older = young.dropna(), older.dropna()
    test = stats.ttest_ind(young, older, equal_var=False)
    pooled = np.sqrt((young.var(ddof=1) + older.var(ddof=1)) / 2)
    return {
        "n_young": int(len(young)),
        "n_older": int(len(older)),
        "young_minus_older_pct": float(young.mean() - older.mean()),
        "cohens_d": float((young.mean() - older.mean()) / pooled),
        "t": float(test.statistic),
        "p": float(test.pvalue),
    }


def by_person(means, task, threat=None):
    """Person x stimulus table for one task, averaged over threat unless one is chosen."""
    rows = means[means["task"] == task]
    if threat is not None:
        rows = rows[rows["threat"] == threat]
    return rows.groupby(["group", "subject", "stimulus"])["pdr_pct"].mean().unstack()


def positive(result):
    key = "mean_difference_pct" if "mean_difference_pct" in result else "young_minus_older_pct"
    return bool(result.get(key, -np.inf) > 0 and result.get("p", 1.0) < ALPHA)


def analyse(means):
    active = by_person(means, "active")
    passive = by_person(means, "passive")
    young = active.xs("young", level="group")
    older = active.xs("older", level="group")
    tests = {
        "active_rare_vs_standard": {
            rare: paired(active[rare], active["standard"]) for rare in RARE
        },
        "passive_rare_vs_standard": {
            rare: paired(passive[rare], passive["standard"]) for rare in RARE
        },
        "passive_threat": paired(
            by_person(means, "passive", True).mean(axis=1),
            by_person(means, "passive", False).mean(axis=1),
        ),
        "active_threat_standard": paired(
            by_person(means, "active", True)["standard"],
            by_person(means, "active", False)["standard"],
        ),
        "active_age": {
            stimulus: welch(young[stimulus], older[stimulus]) for stimulus in ("standard", *RARE)
        },
        "active_age_all_tones": welch(young.mean(axis=1), older.mean(axis=1)),
        "task_relevance_gain": {
            # (active - passive) for each rare tone, minus the same for the standard
            rare: paired(
                (active[rare] - active["standard"]).droplevel("group"),
                (passive[rare] - passive["standard"]).droplevel("group"),
            )
            for rare in RARE
        },
    }
    checks = {
        "rare_beats_standard_in_active": all(
            positive(tests["active_rare_vs_standard"][rare]) for rare in RARE
        ),
        "threat_raises_passive_responses": positive(tests["passive_threat"]),
        "young_beat_older_on_standard_in_active": positive(tests["active_age"]["standard"]),
    }
    gain = {rare: tests["task_relevance_gain"][rare].get("mean_difference_pct") for rare in RARE}
    no_age = {rare: tests["active_age"][rare]["p"] >= ALPHA for rare in RARE}
    hint = max(gain, key=lambda rare: gain[rare] if gain[rare] is not None else -np.inf)
    return (
        tests,
        checks,
        {
            "likely_target_from_task_relevance": hint,
            "rare_tones_without_age_difference": [rare for rare, flag in no_age.items() if flag],
            "note": "a hint only; confirm with the authors or the task script before naming them",
        },
    )


def run(derived_dir):
    trials = pd.read_csv(Path(derived_dir) / "trials.csv")
    means = person_means(trials)
    tests, checks, target_hint = analyse(means)
    people = means.groupby("group")["subject"].nunique().to_dict()
    tones = trials.groupby("group").agg(tones=("kept", "size"), kept_share=("kept", "mean"))
    return {
        "dataset": "Kim, Morales, Senior & Mather auditory oddball, OSF xbcr5 (EyeLink 1000 Plus)",
        "measure": "peak change within 2 s of tone onset, % of the 500 ms pre-tone baseline",
        "sample": {
            "people_with_any_included_task": {k: int(v) for k, v in people.items()},
            "published_pupil_sample": {"young": 63, "older": 63},
            "tones": {g: int(v) for g, v in tones["tones"].items()},
            "kept_share": {g: float(v) for g, v in tones["kept_share"].items()},
            "behaviour_matches_edf_codes": float(trials["behaviour_matches_codes"].mean()),
        },
        "published": PUBLISHED,
        "tests": tests,
        "checks": checks,
        "met": all(checks.values()),
        "target_hint": target_hint,
    }, means


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad oddball-replicate")
    parser.add_argument("--derived-dir", type=Path, default=ODDBALL_DERIVED)
    parser.add_argument("--output-dir", type=Path, default=ODDBALL_RESULTS)
    args = parser.parse_args(argv)
    result, means = run(args.derived_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "row1_oddball_replication.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    means.to_csv(args.derived_dir / "person_means.csv", index=False)  # per person: local only
    print(json.dumps(result["checks"], indent=2), "met:", result["met"])


if __name__ == "__main__":
    main()
