"""The whole pipeline on simulated tau + pupil studies: recordings in, LC Effort Index out.

Each simulated person's effort change is planted at all three loads of the synthetic digit span
task. The unchanged LC Effort Index code scores the recordings without the planted values, and the
index takes the place of the pupil rise in the pre-registered regression.

`--fast` uses the validated fast mode (synthetic/sweep.py), which skips the 120 Hz samples.
`--traces` makes one full study with samples, cleaning and quality control, as a check.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.index.lcei import ds003838_trial_table, fit_reference, raw_features, score
from pupilad.paths import TAU_PUPIL_RESULTS
from pupilad.synthetic import digit_span
from pupilad.synthetic.digit_span import EFFECT_COV_MM2, LOADS, Settings
from pupilad.synthetic.sweep import fast_cohort
from pupilad.tau_pupil.inputs import load_inputs
from pupilad.tau_pupil.people import STRENGTHS, draw, found, regress

N_PEOPLE = 200
N_STUDIES = 50
FIRST_SEED = 50000
# Between-person SD of the effort response in ds003838 at 5 digits (0.226 mm).
DS003838_SD_MM = float(np.sqrt(EFFECT_COV_MM2[0][0]))
SCALES = ("planned", "rescaled")
# Outcome: direction expected when higher tau goes with a smaller rise. The LC Effort Index has no
# sign (it grows with any unusual response), so its expected direction is positive.
OUTCOMES = {"lcei": 1, "low_load_effort": -1, "mean_effort": -1}


def study(tau, pupil, strength, number, scale, n_people=N_PEOPLE):
    """One simulated study: its people, planted change per person (mm) and recording seed."""
    seed = FIRST_SEED + 1000 * list(STRENGTHS).index(strength) + number
    people = draw(tau, pupil, STRENGTHS[strength], 1, n_people, [1, seed])
    people = {k: v[0] if isinstance(v, np.ndarray) else v for k, v in people.items()}
    change = people["rise"] - pupil["healthy_mean_mm"]
    if scale == "rescaled":
        change = change * DS003838_SD_MM / pupil["within_group_sd_mm"]
    return people, change, Settings(n_per_group=n_people // 2, effect_d=0.0, seed=seed)


def subject_ids(n_people):
    return [f"sub-S{i:03d}" for i in range(1, n_people + 1)]


def index_table(trials, dx):
    """LC Effort Index for everyone, against the study's own cognitively normal people."""
    normal = [s for s, d in zip(subject_ids(len(dx)), dx) if d == 0]
    reference = fit_reference(trials[trials["subject"].isin(normal)])
    scores = score(trials, reference)
    raw = raw_features(trials, reference.curves)
    return pd.DataFrame(
        {
            "lcei": scores["lcei"],
            "low_load_effort": scores["digit_span_low_load_effort"],
            "mean_effort": raw["digit_span_mean_effort"],
        }
    )


def analyse(table, people, rho):
    row_of = {s: i for i, s in enumerate(subject_ids(len(people["dx"])))}
    kept = np.array([row_of[s] for s in table.index])
    subset = {k: v[kept] for k, v in people.items() if isinstance(v, np.ndarray)}
    outcomes = {**{name: table[name].to_numpy() for name in OUTCOMES}, "rise": subset["rise"]}
    result = {"n_scored": len(kept)}
    for name, values in outcomes.items():
        usable = np.isfinite(values)
        part = {k: v[usable] for k, v in subset.items()}
        estimate, p = regress(values[usable], part)
        result[name] = {
            "coefficient": float(estimate),
            "p": float(p),
            "found": bool(found(estimate, p, rho, OUTCOMES.get(name, -1))),
            "r_with_true_rise": float(np.corrcoef(values[usable], part["rise"])[0, 1]),
        }
    return result


def fast_study(job):
    tau, pupil, strength, number, scale = job
    people, change, settings = study(tau, pupil, strength, number, scale)
    trials, _ = fast_cohort(settings, extra_mm=change)
    result = analyse(index_table(trials, people["dx"]), people, STRENGTHS[strength])
    return {"strength": strength, "study": number, "scale": scale, **result}


def summarise(rows):
    out = []
    for scale in SCALES:
        for strength, rho in STRENGTHS.items():
            cell = [r for r in rows if r["scale"] == scale and r["strength"] == strength]
            if not cell:
                continue
            out.append(
                {
                    "scale": scale,
                    "strength": strength,
                    "rho": rho,
                    "n_studies": len(cell),
                    "median_people_scored": float(np.median([r["n_scored"] for r in cell])),
                    "share_found": {
                        name: float(np.mean([r[name]["found"] for r in cell]))
                        for name in ("rise", *OUTCOMES)
                    },
                    "median_r_with_true_rise": {
                        name: float(np.median([r[name]["r_with_true_rise"] for r in cell]))
                        for name in OUTCOMES
                    },
                }
            )
    return out


class PlantedRng:
    """A random generator that adds `change` to the first draw of a person's effects, so the
    full-recording generator runs unchanged and draws the same people as the fast mode."""

    def __init__(self, rng, change):
        self._rng, self._change = rng, change

    def multivariate_normal(self, mean, cov):
        return self._rng.multivariate_normal(mean, cov) + self._change

    def __getattr__(self, name):
        return getattr(self._rng, name)


def write_person(job):
    out, seed, number, change = job
    subject = f"sub-S{number:03d}"
    rng = np.random.default_rng([seed, number])
    row = digit_span.participant_row(subject, rng)
    samples, events, behaviour, truth = digit_span.make_person(
        subject, "healthy", Settings(effect_d=0.0, seed=seed), PlantedRng(rng, change)
    )
    (out / "slim").mkdir(parents=True, exist_ok=True)
    samples.to_parquet(out / "slim" / f"{subject}.parquet", index=False)
    for kind, table, name in (("pupil", events, "events"), ("beh", behaviour, "beh")):
        folder = out / "raw" / subject / kind
        folder.mkdir(parents=True, exist_ok=True)
        digit_span.write_tsv(table, folder / f"{subject}_task-memory_{name}.tsv")
    return row, truth


def write_traces(folder, strength, workers, scale="planned", number=0):
    """Write one study's full recordings in the ds003838 layout, ready for the pipeline."""
    _, change, settings = study(*load_inputs(), strength, number, scale)
    out = Path(folder)
    jobs = [(out, settings.seed, i, c) for i, c in enumerate(change, start=1)]
    with ProcessPoolExecutor(workers) as pool:
        rows, truth = zip(*pool.map(write_person, jobs))
    digit_span.write_tsv(pd.DataFrame(rows), out / "raw" / "participants.tsv")
    digit_span.write_tsv(pd.DataFrame(truth), out / "ground_truth.tsv")


def compare_traces(folder, strength, scale="planned", number=0):
    """The full-recording study next to the fast-mode study of the same people."""
    people, change, settings = study(*load_inputs(), strength, number, scale)
    trials = ds003838_trial_table(pd.read_csv(Path(folder) / "derived" / "kept_trials.csv"))
    fast_trials, _ = fast_cohort(settings, extra_mm=change)
    full, fast = (index_table(t, people["dx"]) for t in (trials, fast_trials))
    both = full.join(fast, lsuffix="_full", rsuffix="_fast", how="inner")
    rho = STRENGTHS[strength]
    return {
        "strength": strength,
        "rho": rho,
        "scale": scale,
        "loads": list(LOADS),
        "full_recordings": analyse(full, people, rho),
        "fast_mode": analyse(fast, people, rho),
        "people_in_both": len(both),
        "r_full_vs_fast": {
            name: float(both[f"{name}_full"].corr(both[f"{name}_fast"])) for name in OUTCOMES
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad tau-pupil-pipeline")
    parser.add_argument("mode", choices=["fast", "write-traces", "compare-traces"])
    parser.add_argument("--out", type=Path, default=TAU_PUPIL_RESULTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--folder", type=Path, help="write-traces: where the recordings go")
    parser.add_argument("--strength", choices=list(STRENGTHS), default="strong")
    parser.add_argument("--studies", nargs="+", help="compare-traces: strength=folder pairs")
    args = parser.parse_args(argv)
    if args.mode == "write-traces":
        write_traces(args.folder, args.strength, args.workers)
        return
    if args.mode == "compare-traces":
        pairs = [s.split("=", 1) for s in args.studies]
        name = "pipeline_full_traces.json"
        result = {
            "label": "SIMULATED people; the tau-pupil link is assumed, not measured",
            "studies": [compare_traces(folder, strength) for strength, folder in pairs],
        }
    else:
        tau, pupil = load_inputs(args.out)
        jobs = [
            (tau, pupil, strength, number, scale)
            for scale in SCALES
            for strength in STRENGTHS
            for number in range(N_STUDIES)
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(fast_study, jobs, chunksize=5))
        name = "pipeline.json"
        result = {
            "label": "SIMULATED people; the tau-pupil link is assumed, not measured",
            "n_people": N_PEOPLE,
            "cells": summarise(rows),
        }
    (args.out / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
