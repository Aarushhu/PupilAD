"""SIMULATED prototype: task scores plus a matched or drawn pupil value (docs/analysis_plan_combined_flag.md).

ADNI people are real; their pupil values are not their own. Only group results are written.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pupilad import battery_screen as screen
from pupilad.adni.loaders import ADNI_RAW, read_adni_table
from pupilad.patient_pilot import load as load_patients
from pupilad.paths import PATIENT_AD_FILE, RESULTS_DIR

OUT = RESULTS_DIR / "combined_flag"
DRAWS = 40
NEAREST = 5
OVERLAPS = (0.0, 0.2, 0.35, 0.6)
SHIFTS = {
    "none": {"MCI": 0.0, "Dementia": 0.0},
    "cautious": {"MCI": 0.23, "Dementia": 0.46},
    "published": {"MCI": 0.46, "Dementia": 0.46},
    "hopeful": {"MCI": 0.92, "Dementia": 1.30},
}
BASES = ("current_battery", "upgraded_battery")
MAIN = ("mci_vs_normal", "upgraded_battery", "published", 0.35)
MIN_GAIN, MIN_SHARE, MAX_CONTROL_GAIN = 0.02, 0.95, 0.005


def add_mmse(people, adni_dir=ADNI_RAW):
    table = read_adni_table("MMSE.csv", ["RID", "VISDATE", "MMSCORE"], adni_dir)
    table = table[pd.to_numeric(table["MMSCORE"], errors="coerce").between(0, 30)]
    table["when"] = pd.to_datetime(table["VISDATE"], errors="coerce")
    table = table.merge(people[["date"]], left_on="RID", right_index=True)
    table["gap"] = (table["when"] - table["date"]).dt.days.abs()
    table = table[table["gap"] <= screen.DIAGNOSIS_WINDOW_DAYS].sort_values(["RID", "gap"])
    return people.join(table.groupby("RID")["MMSCORE"].first().rename("mmse"))


def draw_pupil(scores, groups, shifts, overlap, rng):
    """Unit-variance pupil value per diagnosis, correlated with the task score within diagnosis."""
    pupil = np.empty(len(scores))
    for group in np.unique(groups):
        here = groups == group
        z = scores[here] - scores[here].mean()
        noise = rng.standard_normal(here.sum())
        pupil[here] = overlap * z / z.std() + np.sqrt(1 - overlap**2) * noise
        pupil[here] += shifts.get(group, 0.0)
    return pupil


def match_pupil(mmse, donors, rng):
    """Pupil rise of a random one of the donors with the closest MMSE, from a resampled pool."""
    pool = donors.iloc[rng.integers(0, len(donors), len(donors))]
    donor_mmse, rise = pool["mmse"].to_numpy(float), pool["rise_backward"].to_numpy(float)
    gaps = np.abs(np.asarray(mmse, float)[:, None] - donor_mmse) + 1e-6 * rng.random(len(pool))
    nearest = np.argsort(gaps, axis=1)[:, :NEAREST]
    return rise[nearest[np.arange(len(nearest)), rng.integers(0, NEAREST, len(nearest))]]


def auc(people, columns, y):
    return float(roc_auc_score(y, screen.out_of_fold(people, columns, y)))


def summary(base, values, n):
    gains = np.asarray(values) - base
    return {
        "people": n,
        "auc_without_pupil": base,
        "auc_with_pupil": float(np.median(values)),
        "gain": float(np.median(gains)),
        "gain_middle95": [float(v) for v in np.percentile(gains, [2.5, 97.5])],
        "share_of_draws_better": float(np.mean(gains > 0)),
    }


def drawn(task):
    people, contrast, base, setting, overlap, draws, seed = task
    chosen, y = screen.contrast(people, contrast)
    columns = screen.MODELS[base]
    p = np.clip(screen.out_of_fold(chosen, columns, y), 1e-6, 1 - 1e-6)
    scores, groups = np.log(p / (1 - p)), chosen["diagnosis"].to_numpy()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        pupil = draw_pupil(scores, groups, SHIFTS[setting], overlap, rng)
        values.append(auc(chosen.assign(pupil=pupil), [*columns, "pupil"], y))
    name = {"contrast": contrast, "base": base, "setting": setting, "overlap": overlap}
    return {**name, **summary(auc(chosen, columns, y), values, len(chosen))}


def matched(task):
    people, donors, contrast, base, draws, seed = task
    chosen, y = screen.contrast(people.dropna(subset=["mmse"]), contrast)
    columns = screen.MODELS[base]
    rng = np.random.default_rng(seed)
    values, alone = [], []
    for _ in range(draws):
        with_pupil = chosen.assign(pupil=match_pupil(chosen["mmse"], donors, rng))
        values.append(auc(with_pupil, [*columns, "pupil"], y))
        alone.append(auc(with_pupil, ["pupil"], y))
    return {
        "contrast": contrast,
        "base": base,
        **summary(auc(chosen, columns, y), values, len(chosen)),
        "auc_matched_pupil_alone": float(np.median(alone)),
        "auc_with_mmse_instead": auc(chosen, [*columns, "mmse"], y),
    }


def run(people, donors, draws=DRAWS, workers=4):
    grid = list(product(screen.CONTRASTS, BASES, SHIFTS, OVERLAPS))
    draw_tasks = [(people, *g, draws, i) for i, g in enumerate(grid)]
    pairs = product(screen.CONTRASTS, BASES)
    match_tasks = [(people, donors, *g, draws, 1000 + i) for i, g in enumerate(pairs)]
    with ProcessPoolExecutor(workers) as pool:
        matched_rows = pool.map(matched, match_tasks)
        drawn_rows = list(pool.map(drawn, draw_tasks))
        matched_rows = list(matched_rows)

    def find(contrast, base, setting, overlap):
        keys = (contrast, base, setting, overlap)
        names = ("contrast", "base", "setting", "overlap")
        return next(r for r in drawn_rows if tuple(r[k] for k in names) == keys)

    main_row, control = find(*MAIN), find(*MAIN[:2], "none", 0.0)
    helps = main_row["gain"] >= MIN_GAIN and main_row["share_of_draws_better"] >= MIN_SHARE
    mci = people.loc[people["diagnosis"] == "MCI", "mmse"].dropna()
    return {
        "label": "SIMULATED: real ADNI people, pupil values matched from others or drawn",
        "draws": draws,
        "main": {**main_row, "helps_in_theory": bool(helps)},
        "control": {**control, "passed": bool(abs(control["gain"]) <= MAX_CONTROL_GAIN)},
        "share_of_mci_with_mmse_27_or_more": float((mci >= 27).mean()),
        "matched": matched_rows,
        "drawn": drawn_rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad combined-flag")
    parser.add_argument("--adni-dir", type=Path, default=ADNI_RAW)
    parser.add_argument("--patients", type=Path, default=PATIENT_AD_FILE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    development, _ = screen.split(screen.load_people(args.adni_dir))
    people = add_mmse(development, args.adni_dir)
    result = run(people, load_patients(args.patients), workers=args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2) + "\n"
    (args.out / "summary.json").write_text(text, encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("main", "control", "matched")}, indent=2))


if __name__ == "__main__":
    main()
