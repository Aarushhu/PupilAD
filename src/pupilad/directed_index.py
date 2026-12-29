"""Tests of the LC Effort Index with a direction (docs/analysis_plan_directed_index.md).

`tau` and `chain` use simulated people, `mci` uses real recordings with simulated MCI, `reliability`
uses the real healthy recordings and `patients` the El Haj et al. (2022) table. Only group results
are written. A screening signal, not a diagnosis.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from pupilad.index.lcei import TAU_MEASURE
from pupilad.paths import DIRECTED_RESULTS, PATIENT_AD_FILE
from pupilad.synthetic.digit_span import EFFECT_COV_MM2, Settings
from pupilad.tau_pupil.inputs import DIAGNOSES, load_inputs
from pupilad.tau_pupil.people import linear, regress

PUBLISHED_R, PUBLISHED_N = -0.36, 35  # Festa et al. (2026), doi:10.1002/alz.71363
SIZES = (50, 100, 200)
N_STUDIES = 100
CHAIN_PEOPLE = 200
FIRST_SEED = 90000
ALPHA = 0.05
SLOPE = f"digit_span_{TAU_MEASURE}"
# Measure: sign of its relation with tau if higher tau goes with a flatter rise. The old index has
# no direction, so more tau can only show as a larger value.
MEASURES = {"directed": 1, "load_slope": -1, "old_index": 1, "mean_effort": -1}
COLUMNS = {
    "directed": "lcei_directed",
    "load_slope": SLOPE,
    "old_index": "lcei",
    "mean_effort": "digit_span_mean_effort",
}
SENSITIVITY_TARGET = 0.85  # paper, Procedure: threshold selection
RELIABILITY_TARGET = 0.70  # rubric row 3


def fisher_interval(r, n):
    half = stats.norm.ppf(0.975) / np.sqrt(n - 3)
    return tuple(float(v) for v in np.tanh([np.arctanh(r) - half, np.arctanh(r) + half]))


def strengths():
    strong, weak = fisher_interval(PUBLISHED_R, PUBLISHED_N)
    return {"none": 0.0, "low_end": weak, "published": PUBLISHED_R, "high_end": strong}


def true_slope_sd():
    """Between-person SD of the effort change from the lowest to the highest load (mm)."""
    c = np.array([-1.0, 0.0, 1.0])
    return float(np.sqrt(c @ np.asarray(EFFECT_COV_MM2) @ c))


def tilt_mm(tau_z, r):
    """Per-person change at the 3 loads so that tau and the true load slope correlate at `r`."""
    change = true_slope_sd() * r / np.sqrt(1 - r**2) * np.asarray(tau_z)
    return np.outer(change, [-0.5, 0.0, 0.5])


def draw_people(tau, n, seed, mixed):
    """Diagnosis, MMSE, age and log pTau217 from the ADNI group summaries, one study.

    `tau_z` is what the tilt follows. For normal people it is the part of tau that MMSE and age
    don't explain; for the mix of diagnoses it is tau itself, in SDs of the normal group.
    """
    rng = np.random.default_rng([2, seed])
    groups = [tau["groups"][d] for d in DIAGNOSES]
    dx = rng.choice(3, n, p=[g["share"] for g in groups]) if mixed else np.zeros(n, dtype=int)

    def normal(name):
        mean, sd = (np.array([g[name][i] for g in groups])[dx] for i in (0, 1))
        return mean + sd * rng.standard_normal(n)

    mmse, age = np.clip(np.rint(normal("mmse")), 0, 30), normal("age")
    model, own = tau["log_ptau217_on_diagnosis_mmse_age"], rng.standard_normal(n)
    log_tau = linear(model, dx, mmse, age) + model["residual_sd"] * own
    tau_z = own
    if mixed:
        mean, sd = groups[0]["log_ptau217"]
        tau_z = (log_tau - mean) / sd
    return {"dx": dx, "mmse": mmse, "age": age, "log_tau": log_tau, "tau_z": tau_z}


def simulated_scores(people, r, seed):
    """Fast-mode recordings of these people, scored against the study's own normal people."""
    from pupilad.index.lcei import fit_reference, score
    from pupilad.synthetic.sweep import fast_cohort

    n = len(people["dx"])
    settings = Settings(n_per_group=n // 2, effect_d=0.0, seed=seed)
    trials, _ = fast_cohort(settings, extra_mm=tilt_mm(people["tau_z"], r))
    names = [f"sub-S{i:03d}" for i in range(1, n + 1)]
    normal = [s for s, d in zip(names, people["dx"]) if d == 0]
    scores = score(trials, fit_reference(trials[trials["subject"].isin(normal)]))
    kept = np.array([names.index(s) for s in scores.index])
    return scores, {k: v[kept] for k, v in people.items()}


def tau_study(job):
    tau, name, r, n, number = job
    seed = FIRST_SEED + 10000 * list(strengths()).index(name) + 1000 * SIZES.index(n) + number
    scores, people = simulated_scores(draw_people(tau, n, seed, mixed=False), r, seed)
    row = {"strength": name, "r": r, "n_people": n, "study": number, "n_scored": len(scores)}
    for measure, sign in MEASURES.items():
        values = scores[COLUMNS[measure]].to_numpy(float)
        ok = np.isfinite(values)
        estimate, p = regress(values[ok], {k: v[ok] for k, v in people.items()})
        row[f"{measure}_found"] = bool(p < ALPHA and (r == 0 or np.sign(estimate) == sign))
        row[f"{measure}_r"] = float(np.corrcoef(values[ok], people["log_tau"][ok])[0, 1])
    return row


def exact_mcnemar(a, b):
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = stats.binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return {"only_directed": only_a, "only_old": only_b, "p": float(p)}


def summarise_tau(rows):
    runs = pd.DataFrame(rows)
    cells = []
    for (name, n), g in runs.groupby(["strength", "n_people"], sort=False):
        cells.append(
            {
                "strength": name,
                "r": float(g["r"].iloc[0]),
                "n_people": int(n),
                "n_studies": len(g),
                "median_people_scored": float(g["n_scored"].median()),
                "share_found": {m: float(g[f"{m}_found"].mean()) for m in MEASURES},
                "median_r_with_log_tau": {m: float(g[f"{m}_r"].median()) for m in MEASURES},
            }
        )
    null = runs[runs["strength"] == "none"]
    main = runs[(runs["strength"] == "published") & (runs["n_people"] == max(SIZES))]
    false_alarm = float(null["directed_found"].mean())
    test = exact_mcnemar(main["directed_found"].to_numpy(), main["old_index_found"].to_numpy())
    better = main["directed_found"].mean() > main["old_index_found"].mean()
    power = {}
    for measure in MEASURES:
        for name in list(strengths())[1:]:
            enough = [
                c["n_people"]
                for c in cells
                if c["strength"] == name and c["share_found"][measure] >= 0.80
            ]
            power.setdefault(measure, {})[name] = min(enough) if enough else None
    return {
        "label": "SIMULATED people; link strength from Festa et al. (2026), not measured here",
        "pass_a_false_alarms": {
            "share": false_alarm,
            "n_studies": len(null),
            "range": [0.025, 0.075],
            "met": 0.025 <= false_alarm <= 0.075,
            "all_measures": {m: float(null[f"{m}_found"].mean()) for m in MEASURES},
        },
        "pass_b_better_than_old_index": {**test, "met": bool(better and test["p"] < ALPHA)},
        "smallest_tested_n_for_80_percent_power": power,
        "cells": cells,
    }


def d_of(values, dx, group):
    a, b = values[dx == group], values[dx == 0]
    pooled = np.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    )
    return float((a.mean() - b.mean()) / pooled)


def chain_study(job):
    tau, name, r, number = job
    seed = FIRST_SEED + 50000 + 1000 * (name == "none") + number
    scores, people = simulated_scores(draw_people(tau, CHAIN_PEOPLE, seed, mixed=True), r, seed)
    row, dx = {"strength": name, "study": number}, people["dx"]
    for measure, sign in MEASURES.items():
        values = sign * scores[COLUMNS[measure]].to_numpy(float)
        ok = np.isfinite(values)
        for group, label in ((1, "mci"), (2, "dementia")):
            pick = ok & np.isin(dx, (0, group))
            row[f"{measure}_auc_{label}"] = float(roc_auc_score(dx[pick] == group, values[pick]))
            row[f"{measure}_d_{label}"] = d_of(values[ok], dx[ok], group)
    # Change planted in the true slope, before measurement noise.
    planted = -tilt_mm(people["tau_z"], r)[:, 2] * 2
    for group, label in ((1, "mci"), (2, "dementia")):
        gap = planted[dx == group].mean() - planted[dx == 0].mean()
        row[f"planted_d_{label}"] = float(gap / true_slope_sd())
    return row


def quantiles(values):
    return {
        "median": float(np.median(values)),
        "range95": [float(v) for v in np.percentile(values, [2.5, 97.5])],
    }


def summarise_chain(rows):
    runs = pd.DataFrame(rows)
    keys = [c for c in runs if c not in ("strength", "study")]
    out = {name: {k: quantiles(g[k]) for k in keys} for name, g in runs.groupby("strength")}
    null = [out["none"][f"directed_auc_{g}"]["median"] for g in ("mci", "dementia")]
    return {
        "label": "SIMULATED people; tilt depends only on tau, at the published strength",
        "n_people": CHAIN_PEOPLE,
        "n_studies": int((runs["strength"] == "published").sum()),
        "no_link_check": {"median_aucs": null, "met": all(0.45 <= v <= 0.55 for v in null)},
        "results": out,
    }


def mci_jobs():
    """v1/v2's draws and nulls, plus every planted draw again with no change (paired control)."""
    from pupilad.ds003838 import simulated_mci as sim

    planted = sim.jobs_v2(n_null=0)
    control = [(None, repeat, seed) for _, repeat, seed in planted]
    return planted + control + [job for job in sim.jobs_v2() if job[0] is None]


def mci_draw(job):
    """The directed index on one v1/v2 draw of simulated patients. No model is trained."""
    from pupilad.ds003838 import simulated_mci as sim
    from pupilad.evaluation import evaluate
    from pupilad.index.lcei import ds003838_trial_table, fit_reference, score

    profile, repeat, seed = job
    data = sim._DATA
    subjects = data["subjects"]
    rng = np.random.default_rng(seed)
    patients = set(rng.choice(subjects, len(subjects) // 2, replace=False))
    kept = []
    for s in subjects:
        trials = data["trials"][s]
        if s in patients and profile:
            trials, _ = sim.plant_subject(trials, data["traces"][s], sim.profile_mm(profile))
        kept.append(sim.kept_with_d_end(trials))
    trials = ds003838_trial_table(pd.concat(kept, ignore_index=True))
    scores = score(trials, fit_reference(trials))
    y = pd.Series([int(s in patients) for s in scores.index], index=scores.index)
    table = scores[sim.INDEX_FEATURES].assign(y=y).dropna()
    v1, _ = evaluate(
        table[sim.INDEX_FEATURES], table["y"], table.index, n_bootstrap=0, n_permutations=0
    )
    development = ~table.index.isin(v1["test_people"])
    row = {"profile": profile or "none", "repeat": repeat, "seed": seed}
    row["v1_auc"] = v1["cross_validation"]["auc"]
    for measure in ("directed", "load_slope", "old_index"):
        values = MEASURES[measure] * scores.loc[table.index, COLUMNS[measure]]
        row[f"{measure}_auc"] = float(roc_auc_score(table["y"][development], values[development]))
    return row


def summarise_mci(rows):
    runs = pd.DataFrame(rows)
    out = {}
    planted_seeds = runs.loc[runs["profile"] != "none", "seed"]
    control = runs[(runs["profile"] == "none") & runs["seed"].isin(planted_seeds)].set_index("seed")
    runs = runs[(runs["profile"] != "none") | ~runs["seed"].isin(planted_seeds)]
    for profile, g in runs.groupby("profile"):
        over_v1 = g["directed_auc"] - g["v1_auc"]
        out[profile] = {c: quantiles(g[c]) for c in g if c.endswith("_auc")}
        out[profile]["gain_over_v1"] = quantiles(over_v1)
        if profile != "none":
            same = control.loc[g["seed"]]
            for c in ("directed_auc", "load_slope_auc", "old_index_auc", "v1_auc"):
                out[profile][f"same_draws_no_change_{c}"] = quantiles(same[c])
                gain = g[c].to_numpy() - same[c].to_numpy()
                out[profile][f"gain_from_change_{c}"] = quantiles(gain)
        out[profile]["row6_met"] = bool(g["directed_auc"].median() >= 0.85)
        out[profile]["improved"] = bool(over_v1.median() >= 0.05)
    return {"label": "real healthy recordings with SIMULATED MCI added", "profiles": out}


def trials_needed(reliability, target=RELIABILITY_TARGET):
    """How many times more trials give `target` (Spearman-Brown)."""
    return float(target * (1 - reliability) / (reliability * (1 - target)))


def reliability(n_random=200):
    from pupilad.index.lcei import ds003838_trials, fit_reference, split_half_reliability

    trials = ds003838_trials()
    result, _ = split_half_reliability(trials, fit_reference(trials), n_random=n_random)
    out = {}
    for name in ("lcei", "lcei_directed", f"z_{SLOPE}", "z_digit_span_mean_effort"):
        odd_even = result["odd_even"][name]["spearman_brown"]
        random = result["random_splits"][name]
        out[name] = {
            "odd_even": odd_even,
            "random_median": random["median_spearman_brown"],
            "random_range95": [
                random["spearman_brown_2_5_percentile"],
                random["spearman_brown_97_5_percentile"],
            ],
            "met": random["median_spearman_brown"] >= RELIABILITY_TARGET,
            "times_more_trials_for_target": trials_needed(random["median_spearman_brown"]),
        }
    n_people = int(trials["subject"].nunique())
    return {"n_people": n_people, "target": RELIABILITY_TARGET, "measures": out}


def specificity_at_sensitivity(patients, controls, target=SENSITIVITY_TARGET):
    """Smaller = patient. The strictest cut-off that still flags `target` of the patients."""
    cutoff = np.sort(patients)[int(np.ceil(target * len(patients) - 1e-9)) - 1]
    return {
        "sensitivity": float(np.mean(patients <= cutoff)),
        "specificity": float(np.mean(controls > cutoff)),
    }


def patients(path):
    from pupilad.patient_pilot import load

    table = load(path)
    rise = {g: table.loc[table["ad"] == g, "rise_backward"].to_numpy(float) for g in (0, 1)}
    return {
        "label": "real patients, exploratory; cut-off chosen on the same 48 people, so optimistic",
        **specificity_at_sensitivity(rise[1], rise[0]),
    }


def run_pool(function, jobs, workers, **kwargs):
    with ProcessPoolExecutor(workers, **kwargs) as pool:
        return list(pool.map(function, jobs, chunksize=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad directed-index")
    parser.add_argument("test", choices=["tau", "chain", "mci", "reliability", "patients"])
    parser.add_argument("--out", type=Path, default=DIRECTED_RESULTS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--studies", type=int, default=N_STUDIES)
    parser.add_argument("--patients", type=Path, default=PATIENT_AD_FILE)
    args = parser.parse_args(argv)
    if args.test == "tau":
        tau, _ = load_inputs()
        jobs = [
            (tau, name, r, n, i)
            for n in reversed(SIZES)
            for name, r in strengths().items()
            for i in range(args.studies)
        ]
        result = summarise_tau(run_pool(tau_study, jobs, args.workers))
    elif args.test == "chain":
        tau, _ = load_inputs()
        jobs = [
            (tau, name, r, i)
            for name, r in (("published", PUBLISHED_R), ("none", 0.0))
            for i in range(args.studies)
        ]
        result = summarise_chain(run_pool(chain_study, jobs, args.workers))
    elif args.test == "mci":
        from pupilad.ds003838 import simulated_mci as sim

        data = sim.load_real_data()
        result = summarise_mci(
            run_pool(mci_draw, mci_jobs(), args.workers, initializer=sim._init, initargs=(data,))
        )
    elif args.test == "reliability":
        result = reliability()
    else:
        result = patients(args.patients)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    (args.out / f"{args.test}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
