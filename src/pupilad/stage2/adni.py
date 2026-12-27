"""Stage 2 on real ADNI data (rubric rows 10, 11 and 12), next to the synthetic run.

Same method, thresholds and code as `pupilad.stage2.synthetic`: sample-size rule, overlap
trimming, balance check, causal forest and 10-seed stability. Only the people are different.

Cohort: people with two or more plasma pTau217 draws (Fujirebio) at least 1 year apart.
Outcome: change in log pTau217 per year from the first to the last draw, in SD units
(lower = better).
Covariates at the first draw: age, sex, education, APOE4, log pTau217, CDR sum of boxes, MMSE,
years of follow-up, year of the draw, and the other exposures. ADNI has no pupil data, so the
LC Effort Index is not a covariate.

The list of exposures was fixed after counting people but before looking at any outcome:
- Planned: exercise and cognitive training (ADNI has no such field), sleep (stand-in: no sleep
  disturbance on the NPI or NPI-Q sleep item) and atomoxetine.
- Exploratory drug classes with at least 50 users before exclusions.
- Negative control: proton pump inhibitors, not expected to change pTau217.

These are observational comparisons of people already taking a drug (confounding by indication,
prevalent users, survivors who came back). They are not evidence that a drug works or harms.
Only group totals are written; no participant-level data leaves `data/`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pupilad.adni.loaders import (
    ADNI_RAW,
    load_birth_dates,
    load_score_visits,
    nearest_visit,
    read_adni_table,
)
from pupilad.paths import RESULTS_DIR
from pupilad.stage2.synthetic import (
    MAX_SMD,
    MIN_PER_ARM,
    MIN_STABILITY_R,
    N_SEEDS,
    N_TREES,
    OVERLAP,
    balance,
    forest,
    propensity,
)

STAGE2_ADNI_RESULTS = RESULTS_DIR / "stage2_adni"
MIN_FOLLOW_UP_YEARS = 1.0
MED_RECORD_GRACE_DAYS = 180
COGNITION_WINDOW_DAYS = 180
SLEEP_WINDOW_DAYS = 365
# The NPI table stores words and the NPI-Q stores codes (2 = not applicable, left out).
SLEEP_ANSWERS = {"No": 0, "Yes": 1, 0: 0, 1: 1}
NOT_RECORDED = ("exercise", "cognitive_training")
DRUGS = {
    "atomoxetine": "atomoxetine|strattera",
    "cholinesterase_inhibitor": "donepezil|aricept|rivastigmine|exelon|galantamine|razadyne|reminyl",
    "ssri": "sertraline|zoloft|citalopram|celexa|lexapro|fluoxetine|prozac|paroxetine|paxil",
    "beta_blocker": (
        "metoprolol|lopressor|toprol|atenolol|tenormin|carvedilol|coreg|propranolol|inderal|"
        "bisoprolol|nebivolol|bystolic|nadolol"
    ),
    "statin": "atorvastatin|simvastatin|rosuvastatin|pravastatin|lovastatin|lipitor|crestor|zocor|pravachol",
    "ppi": "omeprazole|prilosec|nexium|pantoprazole|protonix|lansoprazole|prevacid",
}
ROLES = {
    "good_sleep": "planned (stand-in)",
    "atomoxetine": "planned",
    "cholinesterase_inhibitor": "exploratory",
    "ssri": "exploratory",
    "beta_blocker": "exploratory",
    "statin": "exploratory",
    "ppi": "negative control",
}
COVARIATES = (
    "age",
    "female",
    "education",
    "apoe4",
    "log_ptau",
    "cdrsb",
    "mmse",
    "follow_up_years",
    "draw_year",
)


def load_ptau_change(adni_dir=ADNI_RAW):
    """First draw and yearly change in log pTau217, for people followed for at least a year."""
    table = read_adni_table(
        "UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv", ["RID", "EXAMDATE", "pT217_F"], adni_dir
    )
    table["date"] = pd.to_datetime(table["EXAMDATE"], errors="coerce")
    table = table[(table["pT217_F"] > 0) & table["date"].notna()].sort_values(["RID", "date"])
    draws = table.groupby("RID").agg(
        date=("date", "first"),
        last=("date", "last"),
        first_value=("pT217_F", "first"),
        last_value=("pT217_F", "last"),
    )
    draws["follow_up_years"] = (draws["last"] - draws["date"]).dt.days / 365.25
    draws = draws[draws["follow_up_years"] >= MIN_FOLLOW_UP_YEARS].copy()
    draws["log_ptau"] = np.log(draws["first_value"])
    change = np.log(draws["last_value"]) - draws["log_ptau"]
    draws["change_per_year"] = change / draws["follow_up_years"]
    return draws[["date", "follow_up_years", "log_ptau", "change_per_year"]]


def drugs_at(anchors, meds):
    """1 if a drug was started by the year of the first draw and had not ended before that year.

    Dates are used by year because many ADNI start dates give only the year. Records written
    more than 180 days after the draw are ignored.
    """
    # Fill blanks first: adding a missing CMMEDO would blank out the whole name.
    name = meds["CMMED"].fillna("").astype(str) + " " + meds["CMMEDO"].fillna("").astype(str)
    meds = meds.assign(
        name=name.str.lower(),
        recorded=pd.to_datetime(meds["VISDATE"], errors="coerce"),
        begin=pd.to_numeric(meds["CMBGNYR_DRVD"], errors="coerce"),
        end=pd.to_numeric(meds["CMENDYR_DRVD"], errors="coerce"),
    )
    meds = meds.merge(anchors["date"].rename("anchor"), left_on="RID", right_index=True)
    year = meds["anchor"].dt.year
    meds = meds[meds["recorded"] <= meds["anchor"] + pd.Timedelta(days=MED_RECORD_GRACE_DAYS)]
    year = year.loc[meds.index]
    current = meds[
        (meds["begin"].isna() | (meds["begin"] <= year))
        & (meds["end"].isna() | (meds["end"] >= year))
    ]
    exposed = pd.DataFrame(index=anchors.index)
    for drug, pattern in DRUGS.items():
        users = current.loc[current["name"].str.contains(pattern, regex=True), "RID"].unique()
        exposed[drug] = exposed.index.isin(users).astype(float)
    # No medication record by the draw means unknown, not "takes nothing".
    exposed.loc[~exposed.index.isin(meds["RID"].unique())] = np.nan
    return exposed


def load_good_sleep(anchors, adni_dir=ADNI_RAW):
    """1 = no sleep disturbance reported on the NPI or NPI-Q, 0 = disturbance."""
    # The NPI table dates visits in EXAMDATE, the NPI-Q in VISDATE.
    tables = []
    for filename in ("NPI.csv", "NPIQ.csv"):
        header = pd.read_csv(adni_dir / filename, nrows=0).columns
        date = next(c for c in ("VISDATE", "EXAMDATE") if c in header)
        table = read_adni_table(filename, ["RID", date, "NPIK"], adni_dir)
        table["date"] = pd.to_datetime(table[date], errors="coerce")
        table["value"] = table["NPIK"].map(SLEEP_ANSWERS)
        tables.append(table.dropna(subset=["date"])[["RID", "date", "value"]])
    visits = pd.concat(tables)
    visits = visits[visits["value"].isin([0, 1])]
    return 1 - nearest_visit(anchors.reset_index(), visits, SLEEP_WINDOW_DAYS)


def build_cohort(adni_dir=ADNI_RAW):
    people = load_ptau_change(adni_dir)
    anchors = people.reset_index()
    people["draw_year"] = people["date"].dt.year
    birth = load_birth_dates(adni_dir).reindex(people.index)
    people["age"] = (people["date"] - birth).dt.days / 365.25
    demographics = read_adni_table("PTDEMOG.csv", ["RID", "PTGENDER", "PTEDUCAT"], adni_dir)
    education = pd.to_numeric(demographics["PTEDUCAT"], errors="coerce")
    demographics["PTEDUCAT"] = education.where(education > 0)
    demographics = demographics.groupby("RID").first().reindex(people.index)
    people["female"] = demographics["PTGENDER"].map({"Male": 0.0, "Female": 1.0})
    people["education"] = demographics["PTEDUCAT"]
    genotype = read_adni_table("APOERES.csv", ["RID", "GENOTYPE"], adni_dir).dropna()
    genotype = genotype.groupby("RID")["GENOTYPE"].first().reindex(people.index)
    people["apoe4"] = genotype.str.contains("4").astype(float).where(genotype.notna())
    for name, filename, column in (("cdrsb", "CDR.csv", "CDRSB"), ("mmse", "MMSE.csv", "MMSCORE")):
        visits = load_score_visits(filename, column, adni_dir)
        people[name] = nearest_visit(anchors, visits, COGNITION_WINDOW_DAYS)
    columns = ["RID", "VISDATE", "CMMED", "CMMEDO", "CMBGNYR_DRVD", "CMENDYR_DRVD"]
    people = people.join(drugs_at(people, read_adni_table("RECCMEDS.csv", columns, adni_dir)))
    people["good_sleep"] = load_good_sleep(people, adni_dir)
    empty = [c for c in people if people[c].isna().all()]
    if empty:
        raise ValueError(f"No values were read for {empty}; check how ADNI codes these fields.")
    return people


def adjusted_difference(Y, t, X):
    """Plain regression with robust errors, as a check on the forest."""
    X = X[:, X.std(axis=0) > 0]
    fit = sm.OLS(Y, sm.add_constant(np.column_stack([t, X]))).fit(cov_type="HC3")
    return {"estimate": float(fit.params[1]), "ci95": [float(v) for v in fit.conf_int()[1]]}


def analyse(people, name, n_seeds=N_SEEDS, n_estimators=N_TREES):
    # Sleep has more missing answers than the other fields, so it is not a covariate for them.
    others = [d for d in DRUGS if d not in (name, "atomoxetine")]
    columns = list(COVARIATES) + others
    complete = people.dropna(subset=[*columns, name, "change_per_year"])
    X, t = complete[columns].to_numpy(float), complete[name].to_numpy(int)
    sd = float(people["change_per_year"].std())
    Y = complete["change_per_year"].to_numpy(float) / sd
    counts = {"exposed": int(t.sum()), "unexposed": int((1 - t).sum())}
    result = {
        "role": ROLES[name],
        "n": counts,
        "row11_enough_people": min(counts.values()) >= MIN_PER_ARM,
    }
    if not result["row11_enough_people"]:
        result["action"] = "too few people: use published effect sizes (plan, Step 6)"
        return result
    score = propensity(X, t)
    inside = (score >= OVERLAP[0]) & (score <= OVERLAP[1])
    X, t, Y = X[inside], t[inside], Y[inside]
    kept = {"exposed": int(t.sum()), "unexposed": int((1 - t).sum())}
    result["share_inside_overlap"] = float(inside.mean())
    result["n_after_overlap"] = kept
    if min(kept.values()) < MIN_PER_ARM:
        result["row11_enough_people"] = False
        result["action"] = "too few people inside the overlap range: use published effect sizes"
        return result
    result["row10_balance"] = balance(X, t, score[inside], columns)
    result["row10_met"] = result["row10_balance"]["max_abs_smd_after"] < MAX_SMD
    per_person, averages = [], []
    for seed in range(n_seeds):
        model = forest(Y, t, X, seed, n_estimators)
        per_person.append(model.effect(X))
        averages.append(float(model.ate(X)))
        if seed == 0:
            low, high = model.ate_interval(X)
            result["average_effect_sd"] = {
                "estimate": averages[0],
                "ci95": [float(low), float(high)],
            }
    pairs = np.corrcoef(np.vstack(per_person))[np.triu_indices(n_seeds, k=1)]
    result["row12_stability"] = {
        "n_seeds": n_seeds,
        "median_pair_r": float(np.median(pairs)),
        "min_pair_r": float(pairs.min()),
        "average_effect_by_seed": averages,
    }
    result["row12_met"] = result["row12_stability"]["median_pair_r"] >= MIN_STABILITY_R
    result["regression_check_sd"] = adjusted_difference(Y, t, X)
    return result


def run(people, n_seeds=N_SEEDS, n_estimators=N_TREES):
    exposures = {name: analyse(people, name, n_seeds, n_estimators) for name in ROLES}
    analysed = [r for r in exposures.values() if r["row11_enough_people"]]
    for name in NOT_RECORDED:
        exposures[name] = {
            "role": "planned",
            "row11_enough_people": False,
            "action": "not recorded in ADNI: use published effect sizes",
        }
    return {
        "synthetic": False,
        "note": "observational ADNI comparison; not evidence that any drug works or harms",
        "n_people": len(people),
        "median_follow_up_years": float(people["follow_up_years"].median()),
        "outcome": "change in log pTau217 per year, SD units",
        "outcome_sd_log_per_year": float(people["change_per_year"].std()),
        "missing": {
            c: int(people[c].isna().sum())
            for c in [*COVARIATES, "good_sleep", "ssri"]
            if people[c].isna().any()
        },
        "rows": {
            "10_balance_met": bool(analysed) and all(r["row10_met"] for r in analysed),
            "11_enough_people": {k: r["row11_enough_people"] for k, r in exposures.items()},
            "12_stability_met": bool(analysed) and all(r["row12_met"] for r in analysed),
        },
        "exposures": exposures,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad stage2-adni")
    parser.add_argument("--adni-dir", type=Path, default=ADNI_RAW)
    parser.add_argument("--output-dir", type=Path, default=STAGE2_ADNI_RESULTS)
    args = parser.parse_args(argv)
    result = run(build_cohort(args.adni_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "stage2_adni.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["rows"], indent=2))


if __name__ == "__main__":
    main()
