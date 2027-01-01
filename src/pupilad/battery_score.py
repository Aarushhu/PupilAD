"""Score one task battery session: pupil trace + load span log -> LC Effort Index.

The load span task (Number Memory in the app and in scripts/run_task_battery.py) has the conditions and loads of the healthy
reference (ds003838), so its trials are cut and cleaned by the same code. What differs:
- the small-baseline rule isn't used, because its 2.3 mm limit was chosen for ds003838 only;
- digits are shown, not spoken, and there are far fewer trials per person.

The reference is in mm. A webcam trace is in pixels, so it needs a scale measured for that session:
the app's ruler step saves one, or `--mm-per-px` gives one. Without a scale, only effort in pixels
is reported and there is no index.

This is a screening signal, not a diagnosis. The index is not steady enough to judge one person
(rubric row 3), and the webcam pupil size hasn't been checked against an eye tracker.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pupilad.ds003838.preprocess import (
    DECIMATION,
    DIGIT_SOA_S,
    MAX_TRIAL_MISSING_FRACTION,
    SAMPLE_RATE_HZ,
    CleanTrace,
    epoch_trial,
)
from pupilad.index.lcei import LCEI_RESULTS, NormativeReference, score
from pupilad.paths import DATA_DIR
from pupilad.preprocessing import MAX_DIAMETER_MM, MIN_DIAMETER_MM, clean_signal
from pupilad.signal import block_means

DEFAULT_LOGS_DIR = DATA_DIR / "task_battery_logs"
REFERENCE = LCEI_RESULTS / "reference_ds003838.json"
CONDITIONS = {"memorize": "memory", "listen": "control"}
LOADS = (5, 9, 13)
# Engineering choices, fixed before any battery session was scored.
MIN_KEPT_PER_CELL = 2
# Every gap between digits must be this close to 2 s. In ds003838 the gaps are 1.89-2.16 s.
MAX_DIGIT_TIMING_ERROR_S = 0.2
# Largest difference in shape between the ruler picture and the recorded video. More means the
# picture was cropped or turned, so the scale can't be carried over.
MAX_ASPECT_DIFFERENCE = 0.01
HEALTHY_PERCENTILE = 0.95
NOTE = "A screening signal, not a diagnosis. Not reliable enough to judge one person."


def load_trace(path, mm_per_px=None):
    """Times, diameters and unit. A trace already in mm is used as it is."""
    table = pd.read_csv(path).dropna(subset=["psychopy_clock_time"])
    table = table.sort_values("psychopy_clock_time").drop_duplicates("psychopy_clock_time")
    times = table["psychopy_clock_time"].to_numpy(dtype=float)
    if "pupil_diameter_mm" in table:
        if mm_per_px is not None:
            raise ValueError("the trace is already in mm, so --mm-per-px isn't needed")
        return times, table["pupil_diameter_mm"].to_numpy(dtype=float), "mm"
    pixels = table["pupil_diameter_px"].to_numpy(dtype=float)
    if mm_per_px is None:
        return times, pixels, "px"
    if not mm_per_px > 0:
        raise ValueError("--mm-per-px must be above 0")
    diameters = pixels * mm_per_px
    found = diameters[np.isfinite(diameters)]
    median = np.median(found) if len(found) else None
    if median is not None and not MIN_DIAMETER_MM <= median <= MAX_DIAMETER_MM:
        raise ValueError(
            f"with this scale the median pupil is {median:.1f} mm, outside "
            f"{MIN_DIAMETER_MM}-{MAX_DIAMETER_MM} mm; check the scale"
        )
    return times, diameters, "mm"


def clean_trace(times, diameters, unit):
    """Same cleaning as `ds003838.preprocess.clean_eye`, from a 30 Hz or faster recording."""
    if len(times) < 2:
        raise ValueError("the pupil trace has no samples")
    invalid = ~np.isfinite(diameters)
    if unit == "mm":
        invalid |= (diameters < MIN_DIAMETER_MM) | (diameters > MAX_DIAMETER_MM)
    signal = clean_signal(times, diameters, invalid, SAMPLE_RATE_HZ)
    values = signal.values[::DECIMATION]
    missing = np.maximum(block_means(signal.invalid, DECIMATION), np.isnan(values).astype(float))
    return CleanTrace(signal.times[::DECIMATION], values, missing, signal.valid_fraction)


def trial_digits(row):
    onsets = np.array(str(row["digit_onsets"]).split(), dtype=float)
    return pd.DataFrame(
        {
            "time": onsets,
            "condition": CONDITIONS[row["condition"]],
            "position": np.arange(1, len(onsets) + 1),
            "load": int(row["load"]),
            "recalled": np.nan,
        }
    )


def timing_error(onsets):
    """Largest difference between a gap between digits and the planned 2 s."""
    return float(np.max(np.abs(np.diff(onsets) - DIGIT_SOA_S)))


def score_trials(log, trace, subject):
    """One row per list, in the layout `pupilad.index.lcei.score` reads, plus why it was dropped."""
    rows = []
    for _, row in log.iterrows():
        digits = trial_digits(row)
        record, _ = epoch_trial(trace, digits)
        load = int(row["load"])
        if not record["complete"]:
            reason = "incomplete list"
        elif timing_error(digits["time"].to_numpy()) > MAX_DIGIT_TIMING_ERROR_S:
            reason = "digit timing off"
        elif record["missing"] > MAX_TRIAL_MISSING_FRACTION:
            reason = "too much missing data"
        elif not np.isfinite(record["baseline_mm"]) or not np.isfinite(record[f"d{load}"]):
            reason = "no baseline or response"
        else:
            reason = "kept"
        rows.append(
            {
                "subject": subject,
                "trial": row["trial"],
                "task": "digit_span",
                "condition": row["condition"],
                "load": load,
                "response": record[f"d{load}"],
                "correct": row["n_recalled"] / load if row["condition"] == "memorize" else np.nan,
                "missing": record["missing"],
                "quality": reason,
            }
        )
    return pd.DataFrame(rows)


def cell_counts(trials):
    kept = trials[trials["quality"] == "kept"]
    counts = kept.groupby(["condition", "load"]).size()
    cells = pd.MultiIndex.from_product([CONDITIONS, LOADS])
    return counts.reindex(cells, fill_value=0)


def mean_effort_by_load(trials):
    """Memorize minus just-watch response at each load, in the trace's unit."""
    kept = trials[trials["quality"] == "kept"]
    means = kept.groupby(["load", "condition"])["response"].mean().unstack("condition")
    if not {"memorize", "listen"} <= set(means):
        return {}
    effort = (means["memorize"] - means["listen"]).dropna()
    return {str(load): float(value) for load, value in effort.items()}


def score_session(log, trace, unit, subject, reference, age=None):
    trials = score_trials(log, trace, subject)
    counts = cell_counts(trials)
    result = {
        "subject": subject,
        "note": NOTE,
        "unit": unit,
        "lists": len(trials),
        "lists_kept": int((trials["quality"] == "kept").sum()),
        "dropped": trials.loc[trials["quality"] != "kept", "quality"].value_counts().to_dict(),
        "fewest_kept_in_a_condition": int(counts.min()),
        "effort_by_load": mean_effort_by_load(trials),
        "index": None,
        "warnings": [],
    }
    if unit != "mm":
        result["warnings"].append("No index: the trace is in pixels, with no usable size scale.")
    elif counts.min() < MIN_KEPT_PER_CELL:
        result["warnings"].append(
            f"No index: every condition and load needs {MIN_KEPT_PER_CELL} usable lists."
        )
    else:
        kept = trials[trials["quality"] == "kept"]
        row = score(kept, reference).iloc[0]
        directed = float(row["lcei_directed"])
        percentile = float(row["reference_percentile"])
        directed_percentile = float(stats.norm.cdf(directed))
        result["index"] = {
            "lcei": float(row["lcei"]),
            "lcei_percentile": percentile,
            "directed": directed,
            "directed_percentile": directed_percentile,
            "load_slope_mm_per_digit": float(row["digit_span_load_slope"]),
            "z_load_slope": float(row["z_digit_span_load_slope"]),
            "mean_effort_mm": float(row["digit_span_mean_effort"]),
            "outside_healthy_range": bool(percentile > HEALTHY_PERCENTILE),
            "flatter_rise_than_healthy": bool(directed_percentile > HEALTHY_PERCENTILE),
        }
    if reference.age_range is not None:
        low, high = reference.age_range
        if age is None:
            result["warnings"].append(f"Age not given; the healthy group is {low:g}-{high:g}.")
        elif not low <= age <= high:
            result["warnings"].append(
                f"Age {age:g} is outside the healthy group's {low:g}-{high:g} years."
            )
    return result, trials


def session_info(logs_dir, subject):
    path = logs_dir / f"{subject}_session.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def saved_scale(info):
    """mm per pixel of the recorded video, from the app's ruler step. None if it wasn't done.

    The ruler is marked on a picture taken before recording, which can have a different resolution.
    """
    scale = info.get("size_scale")
    if not scale:
        return None
    frame_size = (info.get("webcam") or {}).get("frame_size")
    if not frame_size:
        raise ValueError("the recorded video's size isn't saved, so the ruler scale can't be used")
    width, height = frame_size
    aspect_change = (width / height) / (scale["frame_width"] / scale["frame_height"])
    if abs(aspect_change - 1) > MAX_ASPECT_DIFFERENCE:
        raise ValueError("the video has a different shape from the ruler picture")
    return scale["mm_per_px"] * scale["frame_width"] / width


def score_files(logs_dir, subject, mm_per_px=None, reference_path=REFERENCE):
    """Score a session's saved files and write `_battery_trials.csv` and `_battery_score.json`.

    A bad `mm_per_px` raises ValueError. A bad saved scale gives effort in pixels and a warning.
    """
    info = session_info(logs_dir, subject)
    trace_path = logs_dir / f"{subject}_pupil_trace.csv"
    scale_warning = None
    if mm_per_px is not None:
        times, diameters, unit = load_trace(trace_path, mm_per_px)
    else:
        try:
            mm_per_px = saved_scale(info)
            times, diameters, unit = load_trace(trace_path, mm_per_px)
        except ValueError as error:
            scale_warning = f"The ruler scale wasn't used: {error}."
            mm_per_px = None
            times, diameters, unit = load_trace(trace_path)
    trace = clean_trace(times, diameters, unit)
    log = pd.read_csv(
        logs_dir / f"{subject}_loadspan.csv",
        dtype={"digits": str, "response": str, "digit_onsets": str},
    )
    reference = NormativeReference.from_json(reference_path)
    result, trials = score_session(log, trace, unit, subject, reference, info.get("age"))
    result["mm_per_px"] = mm_per_px
    if scale_warning:
        result["warnings"].insert(0, scale_warning)
    trials.to_csv(logs_dir / f"{subject}_battery_trials.csv", index=False)
    (logs_dir / f"{subject}_battery_score.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad battery-score")
    parser.add_argument("--subject_id", required=True)
    parser.add_argument("--logs_dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument(
        "--mm-per-px",
        type=float,
        help="mm per video pixel at the eye, e.g. from a ruler held beside the eye in the video. "
        "Default: the scale from the app's ruler step, if it was done",
    )
    args = parser.parse_args(argv)
    subject, logs = args.subject_id, args.logs_dir
    log_path, trace_path = logs / f"{subject}_loadspan.csv", logs / f"{subject}_pupil_trace.csv"
    if not log_path.exists():
        raise SystemExit(f"No load span log for {subject}: run the Number Memory task first.")
    if not trace_path.exists():
        raise SystemExit(f"No pupil trace for {subject}: run pupilad extract-webcam first.")
    try:
        result = score_files(logs, subject, args.mm_per_px, args.reference)
    except ValueError as error:
        raise SystemExit(f"Can't score {subject}: {error}") from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
