"""Clean each oddball run with the shared pipeline and measure one pupil response per tone.

For each run:
1. Invalid samples are EyeLink blinks and lost pupil (size 0 or missing). The shared
   `clean_signal` widens them by 100 ms, fills gaps up to 0.5 s and low-passes at 4 Hz on a
   100 Hz grid.
2. Each tone's response is measured as in the paper (Kim et al., Methods): the maximum change
   within 2 s after tone onset, relative to the mean of the 500 ms before onset. It is stored in
   tracker units and as percent of that baseline (their Figure 3 uses percent; tracker units
   aren't mm, so percent is the main measure here).
3. A trial is kept if its baseline is at least half valid (`baseline_mean`) and at least half
   of its 2 s window was valid before filling. Trials with a shock in the window are dropped.

Output: `trials.csv`, one row per tone.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.oddball.loaders import (
    STIMULI,
    blink_mask,
    code_types,
    read_behaviour,
    read_edf,
    recordings,
    trial_events,
)
from pupilad.paths import ODDBALL_DERIVED, ODDBALL_RAW
from pupilad.preprocessing import baseline_mean, clean_signal

GRID_HZ = 100.0
BASELINE_S = 0.5  # Kim et al.: "500 ms pre-stimulus baseline window"
RESPONSE_S = 2.0  # Kim et al.: "maximal pupil dilation ... within the 2000 ms window"
MIN_WINDOW_VALID = 0.5  # engineering choice, the same share as the baseline rule


def trial_responses(signal, onsets):
    """Baseline, peak change and valid share for each onset time (s)."""
    step = signal.times[1] - signal.times[0]
    rows = []
    for onset in onsets:
        if not np.isfinite(onset):
            rows.append({"baseline": np.nan, "pdr_units": np.nan, "window_valid": 0.0})
            continue
        before = (signal.times >= onset - BASELINE_S) & (signal.times < onset)
        after = (signal.times >= onset) & (signal.times <= onset + RESPONSE_S)
        baseline = baseline_mean(signal.values[before])
        window = signal.values[after]
        expected = int(round(RESPONSE_S / step)) + 1
        valid_share = float((1 - signal.invalid[after]).sum() / expected) if after.any() else 0.0
        finite = np.isfinite(window)
        peak = float(np.max(window[finite]) - baseline) if finite.any() else np.nan
        rows.append({"baseline": baseline, "pdr_units": peak, "window_valid": valid_share})
    return pd.DataFrame(rows)


def run_trials(row, with_signal=False):
    """One row per tone, and also the cleaned recording if `with_signal`."""
    times, pupil, blinks, messages, rate = read_edf(row["edf"])
    invalid = blink_mask(times, blinks) | ~np.isfinite(pupil) | (pupil <= 0)
    signal = clean_signal(times, np.where(pupil > 0, pupil, np.nan), invalid, GRID_HZ)
    events, shocks = trial_events(messages)
    events["stim_type_codes"] = code_types(events["code"].to_numpy(dtype=float))
    events["stim_type"] = events["stim_type_codes"]
    events["behaviour_matches_codes"] = np.nan
    events["isi_s"] = np.nan
    events["correct"] = np.nan
    if isinstance(row["behaviour"], str):  # some people have no behaviour file (NaN)
        behaviour = read_behaviour(row["behaviour"])
        if len(behaviour) == len(events):
            events["behaviour_matches_codes"] = float(
                (behaviour["stim_type"].to_numpy() == events["stim_type_codes"].to_numpy()).mean()
            )
            events["stim_type"] = behaviour["stim_type"].to_numpy()
            events["isi_s"] = behaviour["isi_s"].to_numpy()
            events["correct"] = behaviour["correct"].to_numpy()
    # Passive runs have no response; their third code is the next trial's start marker.
    if row["task"] == "passive":
        events["response_s"] = np.nan
    events["rt_s"] = events["response_s"] - events["onset_s"]
    events["shock_in_window"] = [
        bool(np.any((shocks >= onset - BASELINE_S) & (shocks <= onset + RESPONSE_S)))
        for onset in events["onset_s"]
    ]
    responses = trial_responses(signal, events["onset_s"].to_numpy(dtype=float))
    table = pd.concat([events.reset_index(drop=True), responses], axis=1)
    table["pdr_pct"] = 100 * table["pdr_units"] / table["baseline"]
    table["kept"] = (
        np.isfinite(table["baseline"])
        & np.isfinite(table["pdr_units"])
        & (table["window_valid"] >= MIN_WINDOW_VALID)
        & ~table["shock_in_window"]
        & table["stim_type"].isin(list(STIMULI))
    )
    table["stimulus"] = table["stim_type"].map(STIMULI)
    table["run_valid_fraction"] = signal.valid_fraction
    table["sample_rate_hz"] = rate
    for key in ("group", "subject", "task", "threat", "run"):
        table[key] = row[key]
    return (table, signal) if with_signal else table


def run(raw_dir, derived_dir, limit=None):
    runs = recordings(raw_dir)
    if limit:
        runs = runs.groupby("group").head(limit)
    parts, skipped = [], []
    for index, row in enumerate(runs.to_dict("records"), start=1):
        try:
            parts.append(run_trials(row))
        except Exception as error:  # a broken file shouldn't stop the other 1,000 runs
            skipped.append(f"{Path(row['edf']).name}\t{error}")
            print(f"skipped {Path(row['edf']).name}: {error}", flush=True)
        if index % 50 == 0:
            print(f"{index}/{len(runs)} runs", flush=True)
    trials = pd.concat(parts, ignore_index=True)
    Path(derived_dir).mkdir(parents=True, exist_ok=True)
    trials.to_csv(Path(derived_dir) / "trials.csv", index=False)
    (Path(derived_dir) / "skipped_runs.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
    print(f"{len(runs) - len(skipped)} of {len(runs)} runs read; {len(skipped)} skipped")
    return trials


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad oddball-preprocess")
    parser.add_argument("--raw-dir", type=Path, default=ODDBALL_RAW)
    parser.add_argument("--derived-dir", type=Path, default=ODDBALL_DERIVED)
    parser.add_argument("--limit", type=int, help="runs per group, for a quick check")
    args = parser.parse_args(argv)
    trials = run(args.raw_dir, args.derived_dir, args.limit)
    print(f"{len(trials)} tones, {trials['kept'].mean():.1%} kept")


if __name__ == "__main__":
    main()
