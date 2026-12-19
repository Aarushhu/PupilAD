"""The 12 pupil features for ds003838 digit span, from the traces saved by `pupilad preprocess`."""

import argparse

import numpy as np
import pandas as pd

from pupilad.ds003838.features import mark_inclusion
from pupilad.ds003838.loaders import (
    load_ds003838_quality,
    load_ds003838_traces,
    load_ds003838_trials,
)
from pupilad.ds003838.preprocess import (
    BASELINE_S,
    DIGIT_SOA_S,
    OUTPUT_RATE_HZ,
    POST_SEQUENCE_S,
    TRACE_LENGTH,
)
from pupilad.paths import DS003838_DERIVED
from pupilad.pupil_features import PUPIL_FEATURES, task_features, trial_features

TRACE_TIMES = np.arange(TRACE_LENGTH) / OUTPUT_RATE_HZ - BASELINE_S


def digit_span_trial_features(trials, traces):
    """One row per kept trial. `traces` maps each subject to its trial-by-time dilation array."""
    if "asymmetry" not in trials:
        raise ValueError("no asymmetry column: run `pupilad preprocess` again to add it")
    if any(array.shape[1] != TRACE_LENGTH for array in traces.values()):
        raise ValueError("traces were saved with another baseline: run `pupilad preprocess` again")
    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=False):
        for row, (_, trial) in enumerate(subject_trials.iterrows()):
            if not trial["keep"]:
                continue
            rows.append(
                {
                    "subject": subject,
                    "trial": trial["trial"],
                    "condition": trial["condition"],
                    "load": trial["load"],
                    **trial_features(
                        TRACE_TIMES,
                        traces[subject][row] + trial["baseline_mm"],
                        task_end_s=DIGIT_SOA_S * trial["load"],
                        recovery_s=POST_SEQUENCE_S,
                        end_window_s=DIGIT_SOA_S,
                        valid_ratio=1 - trial["missing"],
                        asymmetry=trial["asymmetry"],
                    ),
                }
            )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad pupil-features")
    parser.add_argument(
        "--all-subjects", action="store_true", help="include people who failed quality control"
    )
    args = parser.parse_args(argv)
    quality = mark_inclusion(load_ds003838_quality())
    if not args.all_subjects:
        quality = quality[quality["included"]]
    subjects = quality["subject"].tolist()
    if not subjects:
        parser.error("no participants passed quality control")
    by_trial = digit_span_trial_features(
        load_ds003838_trials(subjects), load_ds003838_traces(subjects)
    )
    by_person = task_features(by_trial)
    by_trial.to_csv(DS003838_DERIVED / "pupil_features_by_trial.csv", index=False)
    by_person.to_csv(DS003838_DERIVED / "pupil_features_by_person.csv", index=False)
    print(f"{len(subjects)} participants, {len(by_trial)} trials, {len(PUPIL_FEATURES)} features")
    print("Missing values (%) by trial feature:")
    print((by_trial.isna().mean() * 100).round(1).to_string())
    print(
        f"Wrote pupil_features_by_trial.csv and pupil_features_by_person.csv to {DS003838_DERIVED}"
    )


if __name__ == "__main__":
    main()
