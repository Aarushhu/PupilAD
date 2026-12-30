"""Tests A1-A3 and B1-B5 and the v2 networks. Rules: docs/analysis_plan_superdataset_v2.md.

python scripts/train_superdataset_v2.py --data data/superdataset_v2 --repo . --out results/superdataset_v2 --part A|B|both

Uses the v1 training code and settings as they are (scripts/train_superdataset.py). Locked people are never read.
Only group results go to --out. The trained networks stay in the git-ignored data folder. A research screening signal, not a diagnosis.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

import train_superdataset as base

PUPIL = ["pupil_3", "pupil_6", "pupil_9", "pupil_start"]
TASK_SCORES = [s for s in base.SCORES if s != "pupil_effort"]
V1_SCORES, V1_REFERENCES = list(base.SCORES), base.references
MARGIN_A2, MARGIN_B1, MARGIN_NETWORK, STEADY, MIN_NEW_CASES = 0.005, 0.02, 0.01, 0.70, 30


# ---------------------------------------------------------------- part A: Bachman
def sets_auc(trials, scores, k=5):
    """AUC for sets of k trials of one person and kind, with an interval that resamples people."""
    from pupilad.combined.model import bootstrap, dataset_aucs, sets_of
    sets = sets_of(trials, trials["y"].to_numpy(), scores, k)
    return {"people": int(sets["person"].nunique()), "auc": dataset_aucs(sets)["bachman"], "ci95": bootstrap(sets)["bachman"]}


def own_model(trials):
    """One logistic model for this task alone, scored on people it hasn't seen."""
    from pupilad.combined.features import standardise_within_person
    from pupilad.combined.model import out_of_fold, trial_weights
    trials = trials.reset_index(drop=True)
    y = trials["y"].to_numpy()
    s = out_of_fold(standardise_within_person(trials).to_numpy(), y, trial_weights(trials, y), trials["fold"].to_numpy())
    return {f"{k}_trials": sets_auc(trials, s, k) for k in (1, 5)}


def steadiness(trials, n=2000):
    """Is one person's 2-back minus 0-back the same in each run? One run (ICC(C,1)) and the mean of three (ICC(C,3))."""
    t = trials.assign(run=trials["trial"] // 100000, r=trials[[f"part_{i}" for i in range(1, 6)]].mean(axis=1))
    m = t.groupby(["person", "run", "y"])["r"].mean().unstack()
    x = (m[1] - m[0]).unstack().dropna()
    x = x[x.notna().all(axis=1)].to_numpy()
    if x.shape[1] != 3 or len(x) < 10:
        return {"people": len(x), "note": "too few people with all three runs"}

    def icc(v):
        k = v.shape[1]
        rows = k * v.mean(axis=1).var(ddof=1)
        rest = v - v.mean(axis=1, keepdims=True) - v.mean(axis=0) + v.mean()
        error = (rest ** 2).sum() / ((len(v) - 1) * (k - 1))
        return (rows - error) / (rows + (k - 1) * error), (rows - error) / rows

    rng = np.random.default_rng(0)
    draws = np.array([icc(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    r = np.corrcoef(x.T)
    out = {"people": len(x), "correlations_between_runs": [float(r[0, 1]), float(r[0, 2]), float(r[1, 2])]}
    for i, name in enumerate(("one_run", "mean_of_three_runs")):
        out[name] = {"icc": float(icc(x)[i]), "ci95": [float(q) for q in np.percentile(draws[:, i], [2.5, 97.5])]}
    out["steady_enough"] = bool(out["mean_of_three_runs"]["icc"] >= STEADY)
    return out


def sixth_task(trials):
    """A2. The effort network with and without Bachman, scored on the same people of the first five datasets."""
    old = (trials["dataset"] != "bachman").to_numpy()
    v1 = trials[old].reset_index(drop=True)
    with_it, without = np.full(len(trials), np.nan), np.full(len(v1), np.nan)
    tasks, v1_tasks = sorted(trials["dataset"].unique()), sorted(v1["dataset"].unique())
    for fold in range(5):
        held, held_v1 = (trials["fold"] == fold).to_numpy(), (v1["fold"] == fold).to_numpy()
        nets = [base.fit_effort(trials[~held], tasks, s)[0] for s in base.SEEDS]
        with_it[held] = base.effort_scores(nets, trials[held], tasks)
        nets = [base.fit_effort(v1[~held_v1], v1_tasks, s)[0] for s in base.SEEDS]
        without[held_v1] = base.effort_scores(nets, v1[held_v1], v1_tasks)
        print(f"A2 fold {fold + 1}/5 done", flush=True)
    a, b = base.effort_report(v1, with_it[old]), base.effort_report(v1, without)
    change = base.paired_effort(v1, with_it[old], without)
    extra = trials[~old].reset_index(drop=True)
    return {"with_bachman": a, "without_bachman": b, "with_minus_without": change,
            "keep_bachman": bool(change["difference"] >= -MARGIN_A2),
            "network_on_bachman": {g: sets_auc(extra[use].reset_index(drop=True), with_it[~old][use])
                                   for g, use in (("older", (extra["group"] == "older").to_numpy()),
                                                  ("young", (extra["group"] == "young").to_numpy()))}}


def part_a(trials, people, out):
    b = trials[trials["dataset"] == "bachman"].reset_index(drop=True)
    arm = people.set_index("person_id")["arm"]
    older, control = b["group"] == "older", b["person"].map(arm) == "control"
    result = {"A1_older": own_model(b[older])}
    main = result["A1_older"]["5_trials"]
    result["A1_works"], result["A1_reaches_0.80"] = bool(main["ci95"][0] > 0.5), bool(main["auc"] >= 0.80)
    result["check_older_control_only"] = own_model(b[older & control])
    result["check_young"] = own_model(b[~older])
    result["A3_older"], result["A3_everyone"] = steadiness(b[older]), steadiness(b)
    result["A2"] = sixth_task(trials)
    use = trials if result["A2"]["keep_bachman"] else trials[trials["dataset"] != "bachman"]
    tasks = sorted(use["dataset"].unique())
    nets = [base.fit_effort(use, tasks, s)[0] for s in base.SEEDS]
    torch.save({"tasks": tasks, "setting": base.EFFORT, "nets": [n.state_dict() for n in nets]}, out / "effort_net_v2.pt")
    return result


# ---------------------------------------------------------------- part B: VETSA
def references(train):
    """As in v1, but age and education are scaled on ADNI if it is there, and otherwise on the people given."""
    ref = V1_REFERENCES(train)
    if not (train["source"] == "ADNI").any():
        for c in ("age", "education"):
            v = train[c].dropna()
            ref[c] = (v.mean(), v.std()) if len(v) > 1 and v.std() > 0 else (0.0, 1.0)
    return ref


def configure(sources):
    base.SCORES = [*V1_SCORES, *PUPIL]
    base.INPUTS = [*base.PLAIN, *base.SCORES]
    base.FLAG_SOURCES, base.references = sources, references


def only(table, inputs):
    """The same people with every other input blank."""
    return table.assign(**{c: np.nan for c in [*base.PLAIN, *base.SCORES] if c not in inputs and c != "female"},
                        sex=table["sex"] if "female" in inputs else None)


def cross_validated(table, inputs, network=True):
    """Out-of-fold scores of both models. Twins share a fold."""
    table = only(table, inputs).reset_index(drop=True)
    out = {n: np.full(len(table), np.nan) for n in ("logistic", *(("network",) if network else ()))}
    for fold in range(5):
        held = (table["fold"] == fold).to_numpy()
        train, valid = table[~held], table[held]
        out["logistic"][held] = base.logistic_flag(train, valid)
        if network:
            fits = [base.fit_flag(train, train.head(0), s, use_pupil=False) for s in base.SEEDS]
            out["network"][held] = base.flag_scores(fits, valid, use_pupil=False)
    return out


def gain(table, with_it, without):
    """AUC with and without some inputs. Intervals resample twin pairs."""
    from pupilad.evaluation import auc_with_ci, paired_auc_difference
    y, pair = table["impaired"].to_numpy(), table["pair"].to_numpy()
    return {"people": len(y), "impaired": int(y.sum()), "with": auc_with_ci(y, with_it, pair),
            "without": auc_with_ci(y, without, pair), "gain": paired_auc_difference(y, with_it, without, pair)}


def numbers(difference):
    return difference["difference"], difference["difference_ci95"][0]


def pupil_test(v):
    """The rule of B1 and B3: all inputs with the pupil, against the same inputs without it."""
    task = [c for c in ("age", "education", "apoe4_copies", *TASK_SCORES)]
    a, b = cross_validated(v, [*task, *PUPIL]), cross_validated(v, task)
    from pupilad.evaluation import paired_auc_difference
    y, pair = v["impaired"].to_numpy(), v["pair"].to_numpy()
    better = paired_auc_difference(y, a["network"], a["logistic"], pair)
    point, low = numbers(better)
    chosen = "network" if point >= MARGIN_NETWORK and low > 0 else "logistic"
    out = {m: gain(v, a[m], b[m]) for m in a}
    point, low = numbers(out[chosen]["gain"])
    out.update(network_minus_logistic=better, model_used=chosen, pupil_helps=bool(point >= MARGIN_B1 and low > 0))
    return out


def small_test(v):
    """B2: the pupil alone, and added to age, education and APOE4. No task score, so not circular."""
    from pupilad.evaluation import auc_with_ci
    plain = ["age", "education", "apoe4_copies"]
    alone = cross_validated(v, PUPIL, network=False)["logistic"]
    a, b = (cross_validated(v, i, network=False)["logistic"] for i in ([*plain, *PUPIL], plain))
    return {"pupil_alone": auc_with_ci(v["impaired"].to_numpy(), alone, v["pair"].to_numpy()), "added_to_age_education_apoe4": gain(v, a, b)}


def tau_test(v, n=2000):
    """B4: a smaller rise from 3 to 6 digits against higher p-tau217. Spearman, adjusted for age."""
    t = v.assign(rise=v["pupil_6"] - v["pupil_3"]).dropna(subset=["rise", "plasma_ptau217", "age"])
    if len(t) < 30:
        return {"people": len(t), "note": "not run: tau isn't available"}

    def partial(d):
        r = d[["rise", "plasma_ptau217", "age"]].rank().to_numpy()
        left = [r[:, i] - np.polyval(np.polyfit(r[:, 2], r[:, i], 1), r[:, 2]) for i in (0, 1)]
        return np.corrcoef(*left)[0, 1]

    rho, free = partial(t), len(t) - 3
    p = 2 * stats.t.sf(abs(rho) * np.sqrt(free / (1 - rho ** 2)), free)
    rows, rng = list(t.reset_index(drop=True).groupby("pair").indices.values()), np.random.default_rng(0)
    draws = [partial(t.iloc[np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])]) for _ in range(n)]
    return {"people": len(t), "rho": float(rho), "ci95_pairs": [float(q) for q in np.percentile(draws, [2.5, 97.5])],
            "p": float(p), "linked": bool(p < 0.05 and rho < 0)}


def carry_over(people, visits, v):
    """B5: the ADNI flag, without pupil, scored on VETSA. VETSA only gives the healthy mean and SD of its own tests."""
    from sklearn.linear_model import LogisticRegression

    from pupilad.evaluation import auc_with_ci
    inputs = ["age", "education", "apoe4_copies", *TASK_SCORES]
    adni, v = only(visits, inputs), only(v, inputs).reset_index(drop=True)
    score = np.full(len(v), np.nan)
    for fold in range(5):
        held = (v["fold"] == fold).to_numpy()
        ref = references(pd.concat([adni, v[~held]], ignore_index=True))
        X, Z = (np.hstack(base.flag_inputs(t, ref)) for t in (adni, v[held]))
        model = LogisticRegression(max_iter=5000).fit(X, adni["impaired"], sample_weight=base.flag_weights(adni))
        score[held] = model.decision_function(Z)
    return auc_with_ci(v["impaired"].to_numpy(), score, v["pair"].to_numpy())


def joint_flag(people, visits, out):
    """The v2 flag, trained on ADNI, El Haj and VETSA. Each study's AUC is given on its own."""
    from pupilad.evaluation import auc_with_ci, paired_auc_difference
    configure(("ADNI", "El Haj 2022", "VETSA"))
    memory = people["used_for"].str.contains("memory").to_numpy()
    flag = people["source"].isin(base.FLAG_SOURCES).to_numpy()
    scores = {n: np.full(len(people), np.nan) for n in ("network", "logistic")}

    def rows_of(p, vis):
        return pd.concat([vis, p[p["source"].isin(["El Haj 2022", "VETSA"])]], ignore_index=True)

    for fold in range(5):
        held = (people["fold"] == fold).to_numpy()
        rows = rows_of(people[~held], visits[visits["fold"] != fold])
        fits = [base.fit_flag(rows, people[~held & memory], s) for s in base.SEEDS]
        scores["network"][held & flag] = base.flag_scores(fits, people[held & flag])
        scores["logistic"][held & flag] = base.logistic_flag(rows, people[held & flag])
        print(f"v2 flag fold {fold + 1}/5 done", flush=True)
    result = {}
    for source in base.FLAG_SOURCES:
        here = (people["source"] == source).to_numpy()
        y, pair = people["impaired"].to_numpy()[here], people["pair"].to_numpy()[here]
        result[source] = {n: auc_with_ci(y, s[here], pair) for n, s in scores.items()}
        result[source]["network_minus_logistic"] = paired_auc_difference(y, scores["network"][here], scores["logistic"][here], pair)
    fits = [base.fit_flag(rows_of(people, visits), people[memory], s) for s in base.SEEDS]
    torch.save({"inputs": base.INPUTS, "setting": base.FLAG, "nets": [f[0].state_dict() for f in fits],
                "references": [{"|".join(np.atleast_1d(k)): [float(x) for x in r] for k, r in f[3].items()} for f in fits]},
               out / "flag_net_v2.pt")
    return result


def part_b(people, visits, out):
    v = people[people["source"] == "VETSA"].reset_index(drop=True)
    configure(("VETSA",))
    result = {"men": len(v), "pairs": int(v["pair"].nunique()), "mci": int(v["impaired"].sum()), "B1": pupil_test(v)}
    print("B1 done", flush=True)
    result["B2"] = small_test(v)
    memory_type = v[(v["impaired"] == 0) | (v["memory_type"] == 1)].reset_index(drop=True)
    if memory_type["impaired"].sum() >= MIN_NEW_CASES:
        result["B2_memory_type_mci"] = small_test(memory_type)
    later = v[(v["impaired"] == 0) & v["mci_wave3"].notna()].copy()
    later["impaired"] = later["mci_wave3"].astype(int)
    new = int(later["impaired"].sum())
    result["B3"] = pupil_test(later.reset_index(drop=True)) if new >= MIN_NEW_CASES else {
        "new_cases": new, "note": f"not run: fewer than {MIN_NEW_CASES} new cases"}
    result["B4"] = tau_test(v)
    result["B5"] = carry_over(people, visits, v)
    result["v2_flag"] = joint_flag(people, visits, out)
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=Path("data/superdataset_v2"))
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--out", type=Path, default=Path("results/superdataset_v2"))
    a.add_argument("--part", choices=("A", "B", "both"), default="both")
    a.add_argument("--epochs", type=int, help="ONLY for a quick test that the code runs; never for a real result")
    a = a.parse_args()
    if a.epochs:
        base.EFFORT["epochs"] = base.FLAG["epochs"] = a.epochs
    sys.path.insert(0, str(a.repo / "src"))
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    a.out.mkdir(parents=True, exist_ok=True)
    people = pd.read_csv(a.data / "PRIVATE_superdataset_v2_people.csv", low_memory=False)
    here = set(people["source"])
    for part, source in (("A", "Bachman 2023 (OSF m46q8)"), ("B", "VETSA")):
        if a.part not in (part, "both"):
            continue
        if source not in here:
            print(f"Part {part} skipped: {source} isn't in this build.")
            continue
        if part == "A":
            result = part_a(pd.read_parquet(a.data / "superdataset_v2_trials.parquet"), people, a.data)
        else:
            result = part_b(people, pd.read_csv(a.data / "PRIVATE_superdataset_v2_adni_visits.csv", low_memory=False), a.data)
        name = f"part_{part.lower()}{'_QUICK_TEST' if a.epochs else ''}.json"
        (a.out / name).write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
