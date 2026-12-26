"""Stage 2 on synthetic data with planted effects (rubric rows 10, 11 and 12).

Why synthetic: the ADNI approval is not on record, and the plan says Stage 2 then runs on
made-up people with known effects, to show the method recovers them. Real data is "Phase 2".
Nothing here is an estimate of what any intervention does. The planted effects are scenario
values chosen to test the method; they are not taken from studies.

The made-up cohort (default 1,200 people): age, sex, education, APOE4 carrier, baseline
pTau217 (z), baseline cognition (z) and the LC Effort Index (z, higher = more effort needed).
Each person may report any of four interventions: exercise, cognitive training, good sleep and
atomoxetine. Who reports each one depends on the covariates (confounding), as it would in an
observational cohort. The outcome is the 2-year change in pTau217 (z), lower = better.

Planted effects on the outcome (SD units):
    exercise             -0.25, larger for people with a high LC Effort Index (-0.10 per SD)
    cognitive_training   -0.10
    sleep                -0.15, larger with APOE4 (-0.10)
    atomoxetine          -0.30, but rare (about 4% of people)
    plus a "placebo" intervention with no effect, as a false-positive check

For each intervention, the others are covariates. The method (EconML CausalForestDML):
- Row 11, sample size: at least 50 treated and 50 untreated, before and after overlap trimming,
  or the intervention is reported as "too few; use published effect sizes" (as the plan says
  for real ADNI data).
- Overlap: propensity from cross-fitted gradient boosting, people outside 0.05-0.95 trimmed.
- Row 10, balance: standardized mean difference (SMD) of every covariate after inverse
  propensity weighting; target |SMD| < 0.1 for all.
- Causal forest: average effect with 95% CI, and a per-person effect.
- Row 12, stability: refit with 10 seeds; the per-person effects must correlate r >= 0.80
  (median of the 45 pairs, and the minimum is reported).
- Recovery: the CI covers the planted average effect, and per-person effects track the planted
  ones.

Sources for the method: Athey, Tibshirani & Wager (2019), Annals of Statistics 47:1148-1178
(generalized random forests); Chernozhukov et al. (2018), Econometrics Journal 21:C1-C68
(double machine learning); Austin (2009), Statistics in Medicine 28:3083-3107 (SMD < 0.1 as
the usual balance rule); Crump et al. (2009), Biometrika 96:187-199 (trimming for overlap).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict

from pupilad.paths import RESULTS_DIR

STAGE2_RESULTS = RESULTS_DIR / "stage2_synthetic"
COVARIATES = ("age", "female", "education", "apoe4", "ptau_baseline", "cognition", "lcei")
INTERVENTIONS = ("exercise", "cognitive_training", "sleep", "atomoxetine", "placebo")
MIN_PER_ARM = 50  # ELN rubric row 11
MAX_SMD = 0.1  # ELN rubric row 10 (Austin, 2009)
OVERLAP = (0.05, 0.95)  # plan, Step 6 (Crump et al., 2009)
MIN_STABILITY_R = 0.80  # ELN rubric row 12
N_SEEDS = 10  # ELN rubric row 12
# Forest size. With 400 trees the per-person effects moved between seeds (median r 0.69-0.95
# on the first run); more trees shrink that Monte Carlo noise without changing the method.
N_TREES = 2000


def logistic(x):
    return 1 / (1 + np.exp(-x))


def generate(n=1200, seed=0):
    """Made-up cohort, the planted per-person effects and the outcome."""
    rng = np.random.default_rng(seed)
    people = pd.DataFrame(
        {
            "age": rng.normal(72, 7, n),
            "female": rng.random(n) < 0.55,
            "education": np.clip(rng.normal(16, 2.5, n), 8, 22),
            "apoe4": rng.random(n) < 0.35,
        }
    )
    age_z = (people["age"] - 72) / 7
    people["ptau_baseline"] = 0.4 * age_z + 0.6 * people["apoe4"] + rng.normal(0, 0.9, n)
    people["cognition"] = -0.4 * people["ptau_baseline"] + 0.2 * (people["education"] - 16) / 2.5
    people["cognition"] += rng.normal(0, 0.9, n)
    people["lcei"] = 0.5 * people["ptau_baseline"] - 0.3 * people["cognition"]
    people["lcei"] += rng.normal(0, 0.8, n)
    edu_z = (people["education"] - 16) / 2.5
    # Who reports each intervention depends on the covariates (confounding).
    reports = {
        "exercise": logistic(-0.2 - 0.5 * age_z + 0.4 * edu_z + 0.3 * people["cognition"]),
        "cognitive_training": logistic(-0.8 + 0.5 * edu_z - 0.3 * people["cognition"]),
        "sleep": logistic(0.1 - 0.3 * age_z + 0.2 * people["female"]),
        "atomoxetine": logistic(-3.4 + 0.5 * people["ptau_baseline"] + 0.3 * people["lcei"]),
        "placebo": logistic(-0.5 + 0.4 * people["ptau_baseline"] + 0.3 * age_z),
    }
    for name, probability in reports.items():
        people[name] = (rng.random(n) < probability).astype(int)
    effects = pd.DataFrame(
        {
            "exercise": -0.25 - 0.10 * people["lcei"],
            "cognitive_training": np.full(n, -0.10),
            "sleep": -0.15 - 0.10 * people["apoe4"],
            "atomoxetine": np.full(n, -0.30),
            "placebo": np.zeros(n),
        }
    )
    outcome = 0.3 * people["ptau_baseline"] + 0.2 * age_z - 0.1 * people["cognition"]
    outcome += 0.25 * people["apoe4"] + rng.normal(0, 0.8, n)
    for name in INTERVENTIONS:
        outcome += effects[name] * people[name]
    people["ptau_change"] = outcome
    return people, effects


def smd(x, treated, weights):
    """Weighted standardized mean difference (pooled unweighted SD, as in Austin 2009)."""
    x, treated = np.asarray(x, dtype=float), np.asarray(treated, dtype=bool)
    mean_t = np.average(x[treated], weights=weights[treated])
    mean_c = np.average(x[~treated], weights=weights[~treated])
    pooled = np.sqrt((x[treated].var(ddof=1) + x[~treated].var(ddof=1)) / 2)
    return float((mean_t - mean_c) / pooled) if pooled > 0 else 0.0


def propensity(X, t, seed=0):
    model = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150)
    model.set_params(random_state=seed)
    return cross_val_predict(model, X, t, cv=5, method="predict_proba")[:, 1]


def balance(X, t, score, columns):
    weights = np.where(t == 1, 1 / score, 1 / (1 - score))
    before = {c: smd(X[:, j], t, np.ones(len(t))) for j, c in enumerate(columns)}
    after = {c: smd(X[:, j], t, weights) for j, c in enumerate(columns)}
    return {
        "smd_before": before,
        "smd_after": after,
        "max_abs_smd_before": float(max(abs(v) for v in before.values())),
        "max_abs_smd_after": float(max(abs(v) for v in after.values())),
    }


def forest(Y, t, X, seed, n_estimators=N_TREES):
    from econml.dml import CausalForestDML

    model = CausalForestDML(
        model_y=HistGradientBoostingRegressor(max_depth=3, random_state=seed),
        model_t=HistGradientBoostingClassifier(max_depth=3, random_state=seed),
        discrete_treatment=True,
        n_estimators=n_estimators,
        min_samples_leaf=10,
        cv=5,
        random_state=seed,
    )
    model.fit(Y, t, X=X)
    return model


def analyse(people, effects, name, n_seeds=N_SEEDS, n_estimators=N_TREES):
    columns = list(COVARIATES) + [other for other in INTERVENTIONS if other != name]
    X = people[columns].to_numpy(float)
    t = people[name].to_numpy()
    counts = {"treated": int(t.sum()), "untreated": int((1 - t).sum())}
    result = {"n": counts, "row11_enough_people": min(counts.values()) >= MIN_PER_ARM}
    truth = effects[name].to_numpy()
    if not result["row11_enough_people"]:
        result["action"] = "too few people: use published effect sizes (plan, Step 6)"
        return result
    score = propensity(X, t)
    inside = (score >= OVERLAP[0]) & (score <= OVERLAP[1])
    result["overlap"] = {"range": list(OVERLAP), "share_kept": float(inside.mean())}
    X, t, Y = X[inside], t[inside], people["ptau_change"].to_numpy()[inside]
    truth = truth[inside]
    kept = {"treated": int(t.sum()), "untreated": int((1 - t).sum())}
    result["n_after_overlap"] = kept
    if min(kept.values()) < MIN_PER_ARM:
        result["row11_enough_people"] = False
        result["action"] = (
            "too few people inside the overlap range: use published effect sizes (plan, Step 6)"
        )
        return result
    result["row10_balance"] = balance(X, t, score[inside], columns)
    result["row10_met"] = result["row10_balance"]["max_abs_smd_after"] < MAX_SMD
    per_person, averages = [], []
    for seed in range(n_seeds):
        model = forest(Y, t, X, seed, n_estimators)
        per_person.append(model.effect(X))
        if seed == 0:
            low, high = model.ate_interval(X)
            result["average_effect"] = {
                "estimate": float(model.ate(X)),
                "ci95": [float(low), float(high)],
                "planted": float(truth.mean()),
            }
        averages.append(float(model.ate(X)))
    pairs = np.corrcoef(np.vstack(per_person))[np.triu_indices(n_seeds, k=1)]
    result["row12_stability"] = {
        "n_seeds": n_seeds,
        "median_pair_r": float(np.median(pairs)),
        "min_pair_r": float(pairs.min()),
        "average_effect_by_seed": averages,
    }
    result["row12_met"] = result["row12_stability"]["median_pair_r"] >= MIN_STABILITY_R
    average = result["average_effect"]
    result["recovery"] = {
        "ci_covers_planted": bool(average["ci95"][0] <= average["planted"] <= average["ci95"][1]),
        "ci_excludes_zero": bool(average["ci95"][1] < 0 or average["ci95"][0] > 0),
        "per_person_r_with_planted": (
            float(np.corrcoef(np.mean(per_person, axis=0), truth)[0, 1])
            if truth.std() > 0
            else None
        ),
    }
    return result


def run(n=1200, seed=0, n_seeds=N_SEEDS, n_estimators=N_TREES):
    people, effects = generate(n, seed)
    results = {
        name: analyse(people, effects, name, n_seeds, n_estimators) for name in INTERVENTIONS
    }
    analysed = [r for r in results.values() if r["row11_enough_people"]]
    return {
        "synthetic": True,
        "note": "made-up people and planted effects; not an estimate of any real intervention",
        "n_people": n,
        "seed": seed,
        "rows": {
            "10_balance_met": all(r["row10_met"] for r in analysed),
            "11_enough_people": {k: r["row11_enough_people"] for k, r in results.items()},
            "12_stability_met": all(r["row12_met"] for r in analysed),
        },
        "interventions": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad stage2-synthetic")
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=STAGE2_RESULTS)
    args = parser.parse_args(argv)
    result = run(args.n, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "stage2_synthetic.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["rows"], indent=2))


if __name__ == "__main__":
    main()
