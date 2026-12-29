"""Check the battery scoring on real recordings (results/battery_check/).

`replay`: ds003838 recordings are thinned to 30 Hz, written as the files a battery session makes
(pupil trace in pixels, load span log) and scored with `pupilad battery-score`. The result should
match the ds003838 pipeline. Pixels come from a made-up scale, so this doesn't test the webcam.

`trials`: how the scores behave with only a few lists per condition, from random subsets of the
41 healthy people's trials. Only group results are written. No locked test is run.
"""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.battery_score import REFERENCE, clean_trace, load_trace, score_session
from pupilad.ds003838.events import digit_events
from pupilad.ds003838.loaders import load_ds003838_events, load_ds003838_samples
from pupilad.ds003838.preprocess import (
    LEFT_EYE_ID,
    MIN_CONFIDENCE,
    RIGHT_EYE_ID,
    thin_samples,
)
from pupilad.index.lcei import NormativeReference, ds003838_trials, score
from pupilad.paths import DS003838_DERIVED, RESULTS_DIR

CHECK_RESULTS = RESULTS_DIR / "battery_check"
MM_PER_PX = 0.05  # made up; any value gives the same scores
WEBCAM_RATE_HZ = 30.0
REPEATS = (2, 3, 4, 6)
N_DRAWS = 40
MEASURES = {
    "lcei": "lcei",
    "directed": "lcei_directed",
    "load_slope": "z_digit_span_load_slope",
    "mean_effort": "z_digit_span_mean_effort",
}


def battery_files(samples, digits, folder, subject):
    """Write one real recording the way the task battery would."""
    invalid = (samples["conf"] < MIN_CONFIDENCE) | (samples["blink"] == 1)
    pixels = (samples["diam"] / MM_PER_PX).where(~invalid)
    trace = pd.DataFrame(
        {"psychopy_clock_time": samples["t"].to_numpy(), "pupil_diameter_px": pixels.to_numpy()}
    )
    trace.to_csv(folder / f"{subject}_pupil_trace.csv", index=False)
    rows = []
    for trial, group in digits.groupby("trial"):
        memorize = group["condition"].iloc[0] == "memory"
        rows.append(
            {
                "trial": trial,
                "condition": "memorize" if memorize else "listen",
                "load": int(group["load"].iloc[0]),
                "digits": "",
                "response": "",
                "n_recalled": group["recalled"].sum() if memorize else np.nan,
                "digit_onsets": " ".join(f"{time:.4f}" for time in group["time"]),
            }
        )
    pd.DataFrame(rows).to_csv(folder / f"{subject}_loadspan.csv", index=False)


def replay_one(job):
    subject, eye = job
    samples = thin_samples(load_ds003838_samples(subject), WEBCAM_RATE_HZ)
    samples = samples[samples["eye"] == (LEFT_EYE_ID if eye == "left" else RIGHT_EYE_ID)]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        battery_files(samples, digit_events(load_ds003838_events(subject)), folder, subject)
        times, diameters, unit = load_trace(folder / f"{subject}_pupil_trace.csv", MM_PER_PX)
        log = pd.read_csv(folder / f"{subject}_loadspan.csv", dtype={"digit_onsets": str})
    trace = clean_trace(times, diameters, unit)
    reference = NormativeReference.from_json(REFERENCE)
    result, trials = score_session(log, trace, unit, subject, reference)
    return subject, result, trials


def replay(workers):
    real = ds003838_trials()
    quality = pd.read_csv(DS003838_DERIVED / "quality.csv").set_index("subject")
    people = sorted(real["subject"].unique())
    jobs = [(subject, quality.loc[subject, "eye_used"]) for subject in people]
    with ProcessPoolExecutor(workers) as pool:
        runs = list(pool.map(replay_one, jobs))
    expected = score(real, NormativeReference.from_json(REFERENCE))
    scored = {subject: result["index"] for subject, result, _ in runs if result["index"]}
    got = pd.DataFrame(scored).T.astype(float)
    pairs = {
        "lcei": "lcei",
        "directed": "lcei_directed",
        "load_slope_mm_per_digit": "digit_span_load_slope",
        "mean_effort_mm": "digit_span_mean_effort",
    }
    trials = pd.concat([table for _, _, table in runs])
    both = trials[trials["quality"] == "kept"].merge(
        real, on=["subject", "trial"], suffixes=("_battery", "_ds003838")
    )
    return {
        "people": len(people),
        "people_scored": len(got),
        "lists": len(trials),
        "lists_kept": int((trials["quality"] == "kept").sum()),
        "lists_kept_by_ds003838": len(real),
        "lists_in_both": len(both),
        "list_response_r": float(both["response_battery"].corr(both["response_ds003838"])),
        "list_response_median_difference_mm": float(
            (both["response_battery"] - both["response_ds003838"]).abs().median()
        ),
        "score_r": {k: float(got[k].corr(expected.loc[got.index, v])) for k, v in pairs.items()},
    }


def trials_draw(job):
    repeats, seed = job
    trials = ds003838_trials().reset_index(drop=True)
    reference = NormativeReference.from_json(REFERENCE)
    order = np.random.default_rng([repeats, seed]).random(len(trials))
    cells = ["subject", "condition", "load"]
    rank = trials.assign(order=order).groupby(cells)["order"].rank(method="first")
    first = score(trials[rank <= repeats], reference)
    second = score(trials[(rank > repeats) & (rank <= 2 * repeats)], reference)
    row = {"repeats": repeats, "outside_range": (first["reference_percentile"] > 0.95).mean()}
    row["flatter_rise"] = (first["lcei_directed"] > 1.645).mean()
    # A few people have fewer than 2 x repeats usable lists in a cell; then all of them are used.
    return {**row, **{name: first[c].corr(second[c]) for name, c in MEASURES.items()}}


def few_trials(workers):
    jobs = [(repeats, seed) for repeats in REPEATS for seed in range(N_DRAWS)]
    with ProcessPoolExecutor(workers) as pool:
        draws = pd.DataFrame(pool.map(trials_draw, jobs, chunksize=4))
    out = {}
    for repeats, group in draws.groupby("repeats"):
        out[str(repeats)] = {
            "healthy_people_flagged": {
                "outside_range": float(group["outside_range"].mean()),
                "flatter_rise": float(group["flatter_rise"].mean()),
            },
            "repeat_session_r_median": {name: float(group[name].median()) for name in MEASURES},
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad battery-check")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=CHECK_RESULTS)
    args = parser.parse_args(argv)
    result = {
        "label": "real healthy recordings (ds003838); pixel scale made up; not a webcam test",
        "replay_at_30_hz": replay(args.workers),
        "lists_per_condition_and_load": few_trials(args.workers),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
