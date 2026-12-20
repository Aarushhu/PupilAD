"""Quality-control table for ds003838: trials kept per person, why trials were rejected, and how
many people pass at different cut-offs. Reads the output of `pupilad preprocess`."""

import argparse
import json

import pandas as pd

from pupilad.ds003838.features import MIN_CONTROL_TRIALS_KEPT, MIN_MEMORY_TRIALS_KEPT
from pupilad.ds003838.loaders import load_ds003838_quality, load_ds003838_trials
from pupilad.ds003838.preprocess import MAX_TRIAL_MISSING_FRACTION, MIN_BASELINE_MM
from pupilad.paths import DS003838_RESULTS

# Each person did 108 memory and 54 control trials. The current cut-off is half of each. The
# others are only for comparison and are not used anywhere else.
CUTOFFS = {
    "stricter (three quarters)": (81, 41),
    "current (half)": (MIN_MEMORY_TRIALS_KEPT, MIN_CONTROL_TRIALS_KEPT),
    "looser (one third)": (36, 18),
}


def rejection_reason(trials):
    """First rule each trial fails, checked in this order, or 'kept'."""
    reason = pd.Series("kept", index=trials.index)
    reason[trials["small_baseline"]] = "small baseline"
    reason[trials["baseline_mm"].isna()] = "no baseline"
    reason[trials["missing"] > MAX_TRIAL_MISSING_FRACTION] = "too much missing data"
    reason[~trials["complete"]] = "incomplete sequence"
    return reason


def person_table(trials, quality):
    counts = (
        pd.crosstab(trials["subject"], rejection_reason(trials))
        .reindex(
            columns=[
                "kept",
                "too much missing data",
                "no baseline",
                "small baseline",
                "incomplete sequence",
            ],
            fill_value=0,
        )
        .rename(columns=lambda name: name.replace(" ", "_"))
        .reset_index()
    )
    people = quality[["subject", "eye_used", "valid_frac", "n_mem_kept", "n_ctrl_kept"]]
    table = people.merge(counts, on="subject")
    table["share_kept"] = (table["kept"] / quality["n_trials"].to_numpy()).round(3)
    table["included"] = passes(quality, MIN_MEMORY_TRIALS_KEPT, MIN_CONTROL_TRIALS_KEPT).to_numpy()
    return table


def passes(quality, min_memory, min_control):
    return (quality["n_mem_kept"] >= min_memory) & (quality["n_ctrl_kept"] >= min_control)


def cutoff_summary(quality):
    rows = {}
    for name, (min_memory, min_control) in CUTOFFS.items():
        passed = quality[passes(quality, min_memory, min_control)]
        rows[name] = {
            "min_memory_trials": min_memory,
            "min_control_trials": min_control,
            "people": len(passed),
            "trials_kept": int(passed["n_kept"].sum()),
            "share_of_their_trials_kept": (
                round(float(passed["n_kept"].sum() / passed["n_trials"].sum()), 3)
                if len(passed)
                else None
            ),
        }
    return rows


def quality_report(trials, quality):
    return {
        "people_with_pupil_data": len(quality),
        "trials": len(trials),
        "share_of_all_trials_kept": round(float(trials["keep"].mean()), 3),
        "trials_by_outcome": rejection_reason(trials).value_counts().to_dict(),
        "max_missing_fraction": MAX_TRIAL_MISSING_FRACTION,
        "min_baseline_mm": MIN_BASELINE_MM,
        "cutoffs": cutoff_summary(quality),
    }


def main(argv=None):
    argparse.ArgumentParser(prog="pupilad quality-table").parse_args(argv)
    quality = load_ds003838_quality()
    trials = load_ds003838_trials(quality["subject"])
    if "small_baseline" not in trials:
        raise SystemExit("These files are from an older version. Run `pupilad preprocess` again.")
    report = quality_report(trials, quality)
    DS003838_RESULTS.mkdir(parents=True, exist_ok=True)
    person_table(trials, quality).to_csv(DS003838_RESULTS / "qc_by_person.csv", index=False)
    (DS003838_RESULTS / "qc_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
