"""Clean the Stroop recordings with the project's shared pipeline and average them in blocks.

Steps for each recording (one person, one trial):
1. Mark blinks, lost pupil and sizes outside 1.5-9 mm as invalid, widen by 100 ms, fill gaps
   up to 0.5 s and low-pass at 4 Hz on a 100 Hz grid (`pupilad.preprocessing.clean_signal`).
2. Give each grid point the interest area (item) of the nearest raw sample.
3. Average the cleaned pupil over the grid points inside each block of 5 items.

This follows the authors' order (clean the whole recording, then average by block). Their own
cleaning was gazeR: blinks widened by 100 ms, an 11-sample Hann filter and cubic
interpolation of every gap (Preprocessing_Pupil.R). Ours fills gaps only up to 0.5 s, so long
losses stay missing instead of being bridged.

Output: `block_means.csv` with one row per subject, task, condition and block, plus the share
of the block's samples that were valid before filling (`valid_fraction`).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.paths import STROOP_DERIVED, STROOP_RAW
from pupilad.preprocessing import MAX_DIAMETER_MM, MIN_DIAMETER_MM, clean_signal
from pupilad.stroop.loaders import CONDITIONS, TASKS, block_map, cached_samples, excluded

GRID_HZ = 100.0  # well above the 4 Hz low-pass, and 10x fewer points than the raw 1000 Hz


def recording_blocks(recording, mapping, use_trial_as_item):
    """Block means for one recording. `recording` is a time-sorted frame from parse_sample_report."""
    times = recording["time_s"].to_numpy()
    pupil = recording["pupil_mm"].to_numpy()
    invalid = (
        recording["blink"].to_numpy()
        | ~np.isfinite(pupil)
        | (pupil < MIN_DIAMETER_MM)
        | (pupil > MAX_DIAMETER_MM)
    )
    signal = clean_signal(times, pupil, invalid, GRID_HZ)
    nearest = np.clip(np.searchsorted(times, signal.times), 0, len(times) - 1)
    if use_trial_as_item:
        items = np.full(len(signal.times), recording["trial"].iloc[0], dtype=float)
    else:
        items = recording["ia"].to_numpy()[nearest]
    item_index = np.where(np.isfinite(items) & (items >= 1) & (items <= 60), items, 0).astype(int)
    blocks = mapping[item_index]
    rows = []
    for block in np.unique(blocks[blocks > 0]):
        inside = blocks == block
        values = signal.values[inside]
        rows.append(
            {
                "block": int(block),
                "pupil_sum": float(np.nansum(values)),
                "n_samples": int(np.isfinite(values).sum()),
                "n_points": int(inside.sum()),
                "valid_points": float((1 - signal.invalid[inside]).sum()),
            }
        )
    return rows


def file_blocks(samples, task, condition):
    mapping = block_map(task)
    rows = []
    for (subject, trial), recording in samples.groupby(["subject", "trial"], sort=True):
        if excluded(subject, task):
            continue
        recording = recording.sort_values("time_s")
        for row in recording_blocks(recording, mapping, use_trial_as_item=task == "SNI"):
            rows.append({"subject": subject, "task": task, "condition": condition, **row})
    return pd.DataFrame(rows)


def block_means(parts):
    """Pool recordings (SNI has 5 trials per block) into one mean per subject x task x block."""
    keys = ["subject", "task", "condition", "block"]
    pooled = parts.groupby(keys, as_index=False)[
        ["pupil_sum", "n_samples", "n_points", "valid_points"]
    ].sum()
    pooled["pupil_mm"] = pooled["pupil_sum"] / pooled["n_samples"].where(pooled["n_samples"] > 0)
    pooled["valid_fraction"] = pooled["valid_points"] / pooled["n_points"]
    return pooled[keys + ["pupil_mm", "valid_fraction", "n_points"]]


def run(raw_dir, derived_dir):
    parts, missing = [], []
    for task in TASKS:
        for condition in CONDITIONS:
            samples = cached_samples(raw_dir, derived_dir, task, condition)
            if samples is None:
                missing.append(f"{task}_{condition}")
                continue
            parts.append(file_blocks(samples, task, condition))
            print(f"{task} {condition}: {samples['subject'].nunique()} people", flush=True)
    table = block_means(pd.concat(parts, ignore_index=True))
    derived_dir = Path(derived_dir)
    derived_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(derived_dir / "block_means.csv", index=False)
    (derived_dir / "missing_files.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    return table, missing


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad stroop-preprocess")
    parser.add_argument("--raw-dir", type=Path, default=STROOP_RAW)
    parser.add_argument("--derived-dir", type=Path, default=STROOP_DERIVED)
    args = parser.parse_args(argv)
    table, missing = run(args.raw_dir, args.derived_dir)
    print(f"{len(table)} block means; missing files: {missing or 'none'}")


if __name__ == "__main__":
    main()
