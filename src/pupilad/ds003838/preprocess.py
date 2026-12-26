import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pupilad.ds003838.events import digit_events, is_complete_sequence
from pupilad.ds003838.loaders import (
    load_ds003838_events,
    load_ds003838_participants,
    load_ds003838_samples,
    subjects_with_samples,
)
from pupilad.paths import DS003838_DERIVED
from pupilad.preprocessing import (
    MAX_DIAMETER_MM,
    MIN_DIAMETER_MM,
    baseline_too_small,
    clean_signal,
    subtract_baseline,
)
from pupilad.pupil_features import eye_asymmetry
from pupilad.signal import block_means, invalid_sample_mask

SAMPLE_RATE_HZ = 120.0
OUTPUT_RATE_HZ = 20.0
DECIMATION = int(SAMPLE_RATE_HZ / OUTPUT_RATE_HZ)
# Pupil Labs suggest treating detections below 0.6 confidence as unreliable.
MIN_CONFIDENCE = 0.6

# The 3 s baseline period of the experiment: after the memorize/listen instruction and before the
# first digit (Pavlov et al., 2022, Sci Data 9:325). It was 0.5 s until 19 Dec 2026 and 5 s until
# 20 Dec 2026. 5 s also covered about 2 s of the instruction.
BASELINE_S = 3.0
# Smallest believable baseline in this dataset. Chosen by eye on 20 Dec 2026 from a histogram of
# baselines, as Mathot et al. (2018) advise, before any results with this rule were seen. Baselines
# below about 2.3 mm form a small separate bump. It applies to ds003838 only.
MIN_BASELINE_MM = 2.3
DIGIT_SOA_S = 2.0
POST_SEQUENCE_S = 2.0
MAX_LOAD = 13
MAX_TRIAL_MISSING_FRACTION = 0.30
DIGIT_WINDOWS = MAX_LOAD + 1
TRACE_LENGTH = int((DIGIT_SOA_S * MAX_LOAD + POST_SEQUENCE_S + BASELINE_S) * OUTPUT_RATE_HZ)

RIGHT_EYE_ID = 0
LEFT_EYE_ID = 1
EYE_SWITCH_MARGIN = 0.15


@dataclass
class CleanTrace:
    times: np.ndarray
    diameter_mm: np.ndarray
    missing_fraction: np.ndarray
    valid_fraction: float


def thin_samples(samples, input_rate_hz):
    """Keep every n-th sample of each eye, as a camera at `input_rate_hz` would record.

    Used for the 30 Hz robustness check (ELN rubric row 9): webcams record at about 30 frames per
    second. Everything after this step is unchanged; cleaning still interpolates onto the same
    120 Hz grid, low-passes at 4 Hz and steps down to 20 Hz. This tests the sampling rate only,
    not the lower precision of a webcam.
    """
    step = SAMPLE_RATE_HZ / input_rate_hz
    if step < 1 or abs(step - round(step)) > 1e-9:
        raise ValueError(f"input rate must divide {SAMPLE_RATE_HZ:g} Hz, got {input_rate_hz:g}")
    step = int(round(step))
    if step == 1:
        return samples
    samples = samples.sort_values("t", kind="stable")
    position = samples.groupby("eye").cumcount()
    return samples[position % step == 0]


def clean_eye(samples):
    samples = samples.sort_values("t").drop_duplicates("t")
    diameter = samples["diam"].to_numpy(dtype=float)
    invalid = invalid_sample_mask(
        samples["conf"].to_numpy(),
        samples["blink"].to_numpy(),
        diameter,
        MIN_CONFIDENCE,
        MIN_DIAMETER_MM,
        MAX_DIAMETER_MM,
    )
    signal = clean_signal(samples["t"].to_numpy(), diameter, invalid, SAMPLE_RATE_HZ)
    decimated = signal.values[::DECIMATION]
    missing = np.maximum(
        block_means(signal.invalid, DECIMATION), np.isnan(decimated).astype(float)
    )
    return CleanTrace(signal.times[::DECIMATION], decimated, missing, signal.valid_fraction)


def choose_eye(traces_by_eye, dominant_eye_id):
    chosen = dominant_eye_id if dominant_eye_id in traces_by_eye else next(iter(traces_by_eye))
    other = LEFT_EYE_ID if chosen == RIGHT_EYE_ID else RIGHT_EYE_ID
    if (
        other in traces_by_eye
        and traces_by_eye[other].valid_fraction
        > traces_by_eye[chosen].valid_fraction + EYE_SWITCH_MARGIN
    ):
        chosen = other
    return chosen


def digit_window_means(relative_times, relative_diameter, load):
    means = {}
    for digit in range(1, DIGIT_WINDOWS + 1):
        in_window = (relative_times >= DIGIT_SOA_S * (digit - 1)) & (
            relative_times < DIGIT_SOA_S * digit
        )
        usable = (
            digit <= load + 1
            and in_window.any()
            and np.isfinite(relative_diameter[in_window]).any()
        )
        means[f"d{digit}"] = float(np.nanmean(relative_diameter[in_window])) if usable else np.nan
    return means


def epoch_trial(trace, trial_digits):
    onset = trial_digits["time"].iloc[0]
    load = int(trial_digits["load"].iloc[0])
    condition = trial_digits["condition"].iloc[0]
    in_window = (trace.times >= onset - BASELINE_S) & (
        trace.times < onset + DIGIT_SOA_S * load + POST_SEQUENCE_S
    )
    relative_times = trace.times[in_window] - onset
    segment = trace.diameter_mm[in_window]
    missing = float(trace.missing_fraction[in_window].mean()) if len(segment) else 1.0
    pre_onset = relative_times < 0
    baseline = np.nanmean(segment[pre_onset]) if pre_onset.any() else np.nan
    relative_diameter = subtract_baseline(segment, baseline)
    complete = is_complete_sequence(trial_digits)
    record = {
        "condition": condition,
        "load": load,
        "complete": complete,
        "n_recalled": trial_digits["recalled"].sum() if condition == "memory" else np.nan,
        "baseline_mm": baseline,
        "missing": missing,
        "small_baseline": bool(baseline_too_small(baseline, MIN_BASELINE_MM)),
        "keep": bool(
            complete
            and missing <= MAX_TRIAL_MISSING_FRACTION
            and np.isfinite(baseline)
            and not baseline_too_small(baseline, MIN_BASELINE_MM)
        ),
        **digit_window_means(relative_times, relative_diameter, load),
    }
    trace_row = np.full(TRACE_LENGTH, np.nan, dtype=np.float32)
    n_samples = min(len(relative_diameter), TRACE_LENGTH)
    trace_row[:n_samples] = relative_diameter[:n_samples]
    return record, trace_row


def trial_asymmetry(traces_by_eye, trial_digits):
    """Left-right difference while the digits play. NaN unless both eyes were recorded."""
    if LEFT_EYE_ID not in traces_by_eye or RIGHT_EYE_ID not in traces_by_eye:
        return np.nan
    left, right = traces_by_eye[LEFT_EYE_ID], traces_by_eye[RIGHT_EYE_ID]
    onset = trial_digits["time"].iloc[0]
    end = onset + DIGIT_SOA_S * int(trial_digits["load"].iloc[0])
    in_task = (left.times >= onset) & (left.times < end)
    right_mm = np.interp(
        left.times[in_task], right.times, right.diameter_mm, left=np.nan, right=np.nan
    )
    return eye_asymmetry(left.diameter_mm[in_task], right_mm)


def epoch_subject(subject, trace, digits, traces_by_eye):
    records, traces = [], []
    for trial_number, trial_digits in digits.groupby("trial"):
        record, trace_row = epoch_trial(trace, trial_digits)
        record["asymmetry"] = trial_asymmetry(traces_by_eye, trial_digits)
        records.append({"subject": subject, "trial": trial_number, **record})
        traces.append(trace_row)
    return pd.DataFrame(records), np.array(traces, dtype=np.float32)


def dominant_eye_id(subject, participants):
    return LEFT_EYE_ID if participants.loc[subject, "eye"] == "l" else RIGHT_EYE_ID


def quality_summary(subject, participants, eye_id, trace, trials):
    kept = trials[trials["keep"]]
    return {
        "subject": subject,
        "eye_used": "left" if eye_id == LEFT_EYE_ID else "right",
        "dominant": participants.loc[subject, "eye"],
        "valid_frac": round(trace.valid_fraction, 3),
        "n_trials": len(trials),
        "n_kept": len(kept),
        "n_mem_kept": int((kept["condition"] == "memory").sum()),
        "n_ctrl_kept": int((kept["condition"] == "control").sum()),
        "mean_baseline_mm": round(float(trials["baseline_mm"].mean()), 3),
    }


def preprocess_subject(subject, input_rate_hz=SAMPLE_RATE_HZ):
    participants = load_ds003838_participants()
    samples = thin_samples(load_ds003838_samples(subject), input_rate_hz)
    traces_by_eye = {
        eye_id: clean_eye(eye_samples)
        for eye_id, eye_samples in samples.groupby("eye")
        if len(eye_samples)
    }
    eye_id = choose_eye(traces_by_eye, dominant_eye_id(subject, participants))
    trace = traces_by_eye[eye_id]
    trials, traces = epoch_subject(
        subject, trace, digit_events(load_ds003838_events(subject)), traces_by_eye
    )
    output_dir = DS003838_DERIVED / "trials"
    output_dir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output_dir / f"{subject}_trials.csv", index=False)
    np.save(output_dir / f"{subject}_traces.npy", traces)
    summary = quality_summary(subject, participants, eye_id, trace, trials)
    (output_dir / f"{subject}_qc.json").write_text(json.dumps(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad preprocess")
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument(
        "--input-rate-hz",
        type=float,
        default=SAMPLE_RATE_HZ,
        help="keep only this many samples per second per eye (30 for the webcam-rate check)",
    )
    args = parser.parse_args(argv)
    for subject in args.subjects or subjects_with_samples():
        print(json.dumps(preprocess_subject(subject, args.input_rate_hz)), flush=True)


if __name__ == "__main__":
    main()
