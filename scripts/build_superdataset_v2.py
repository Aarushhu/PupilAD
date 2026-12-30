"""Superdataset v2: v1 unchanged, plus Bachman and VETSA. Rules: docs/analysis_plan_superdataset_v2.md.

python scripts/build_superdataset_v2.py --v1 data/superdataset --repo . --out data/superdataset_v2
    --bachman "<Bachman folder>"                          add part A
    --vetsa "<VETSA folder>" --vetsa-map docs/vetsa_variables.json    add part B
    --locked                                              write ONLY the locked new people, for the final test

Works with either new dataset alone. v1's rows, values and folds are copied as they are.
Writes PRIVATE_superdataset_v2_people.csv, PRIVATE_superdataset_v2_adni_visits.csv, superdataset_v2_trials.parquet.
PRIVATE files hold ADNI and VETSA rows: never share, commit or upload them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import bachman_trials
import vetsa_people

NEW_COLUMNS = ["pair", "memory_type", "pupil_3", "pupil_6", "pupil_9", "pupil_start", "mci_wave3"]


def bachman_parts(raw, jobs):
    """Kept trials of people with enough of them, and one row per person. Both keep only usable people."""
    from pupilad.combined.features import keep_good_people
    every, scale = bachman_trials.extract(raw, jobs)
    trials = keep_good_people(every)
    who = bachman_trials.people(raw)
    who.index = f"{bachman_trials.DATASET}:" + who.index
    response = trials[[f"part_{i}" for i in range(1, 6)]].mean(axis=1) / trials["person"].map(scale)  # recorded unit
    g = response.groupby([trials["person"], trials["y"]]).mean().unstack()
    who = who.reindex(g.index)
    age, sex, school = (who[c] if c in who else pd.Series(np.nan, index=who.index) for c in ("age", "sex", "edu"))
    people = pd.DataFrame({
        "person_id": g.index, "source": bachman_trials.SOURCE, "task": "spoken n-back", "diagnosis": "healthy",
        "age": pd.to_numeric(age, errors="coerce").to_numpy(), "age_group": who["age_group"].to_numpy(),
        "sex": sex.astype(str).str.lower().map({"female": "f", "f": "f", "male": "m", "m": "m"}).to_numpy(),
        "education": pd.to_numeric(school, errors="coerce").to_numpy(), "mmse": who["mmse"].to_numpy(),
        "pupil_easy": g[0].to_numpy(), "pupil_hard": g[1].to_numpy(), "pupil_effort": (g[1] - g[0]).to_numpy(),
        "pupil_unit": ["mm" if scale[p] == 1 else "authors' unit" for p in g.index],
        "n_trials": trials.groupby("person").size().reindex(g.index).to_numpy(),
        "contrast": "2-back minus 0-back, non-target trials", "arm": who["group"].to_numpy(),
        "impaired": 0, "used_for": "description"})
    counts = {"trials read": len(every), "people read": every["person"].nunique(), "people kept": len(people)}
    return trials, people, counts


def add_bachman(raw, jobs, locked):
    from build_linked_dataset import z_against_healthy
    from pupilad.combined.model import person_folds, split_people
    trials, people, counts = bachman_parts(raw, jobs)
    test = set(split_people(trials))
    keep_t, keep_p = trials["person"].isin(test) == locked, people["person_id"].isin(test) == locked
    trials, people = trials[keep_t].reset_index(drop=True), people[keep_p].reset_index(drop=True)
    trials["fold"] = -1 if locked else person_folds(trials)
    people["fold"] = people["person_id"].map(trials.groupby("person")["fold"].first())
    if not locked:
        people["pupil_effort_z"] = z_against_healthy(people, "pupil_effort")
    counts["people locked"] = len(test)
    return trials, people, counts


def add_vetsa(folder, mapping, locked):
    """20% of twin pairs locked, balanced by MCI group. Then five folds. A pair is never divided."""
    t = vetsa_people.build(folder, mapping)
    t["impaired"], t["used_for"] = (t["diagnosis"] != "healthy").astype(int), "diagnosis"

    def groups(table):
        out = np.full(len(table), -1)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        for number, (_, held) in enumerate(cv.split(table, table["impaired"], table["pair"])):
            out[held] = number
        return out

    test = groups(t) == 0
    t, n = t[test == locked].reset_index(drop=True), int(test.sum())
    t["fold"] = -1 if locked else groups(t)
    return t, {"people": len(t), "people locked": n}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--v1", type=Path, default=Path("data/superdataset"))
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--out", type=Path, default=Path("data/superdataset_v2"))
    a.add_argument("--bachman", type=Path)
    a.add_argument("--vetsa", type=Path)
    a.add_argument("--vetsa-map", type=Path)
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--locked", action="store_true")
    a = a.parse_args()
    if a.out.resolve() == a.v1.resolve():
        raise SystemExit("v2 needs its own folder. v1 is never overwritten.")
    if not a.bachman and not a.vetsa:
        raise SystemExit("Give --bachman, --vetsa or both. Without them v2 would be the same as v1.")
    if a.vetsa and not a.vetsa_map:
        raise SystemExit("--vetsa needs --vetsa-map.")
    sys.path.insert(0, str(a.repo / "src"))
    people, trials, counts = [], [], {}
    if a.bachman:
        t, p, counts["Bachman"] = add_bachman(a.bachman, a.jobs, a.locked)
        trials.append(t)
        people.append(p)
    if a.vetsa:
        p, counts["VETSA"] = add_vetsa(a.vetsa, a.vetsa_map, a.locked)
        people.append(p)
    a.out.mkdir(parents=True, exist_ok=True)
    exact = {"float_precision": "round_trip", "low_memory": False}  # keeps v1's numbers to the last digit
    v1 = pd.read_csv(a.v1 / "PRIVATE_superdataset_people.csv", **exact)
    v1_trials = pd.read_parquet(a.v1 / "superdataset_trials.parquet")
    columns = [*v1.columns, "arm", *NEW_COLUMNS]
    if a.locked:
        pd.concat(people, ignore_index=True).reindex(columns=columns).to_csv(a.out / "PRIVATE_locked_v2_people.csv", index=False)
        if trials:
            trials[0][v1_trials.columns].to_parquet(a.out / "locked_v2_trials.parquet", index=False)
        print("Locked new people written. Score them once.")
        return
    new = pd.concat(people, ignore_index=True)
    table = pd.concat([v1, new], ignore_index=True).reindex(columns=columns)
    table["pair"] = table["pair"].fillna(table["person_id"])  # everyone else is their own group
    if table["person_id"].duplicated().any():
        raise SystemExit("A person appears twice.")
    table.to_csv(a.out / "PRIVATE_superdataset_v2_people.csv", index=False)
    pd.read_csv(a.v1 / "PRIVATE_superdataset_adni_visits.csv", **exact).to_csv(
        a.out / "PRIVATE_superdataset_v2_adni_visits.csv", index=False)
    both = pd.concat([v1_trials, *(t[v1_trials.columns] for t in trials)], ignore_index=True)
    both.to_parquet(a.out / "superdataset_v2_trials.parquet", index=False)
    (a.out / "build_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(table.groupby(["source", "diagnosis", "age_group"]).size().to_string())
    print(len(table), "people;", int(table["pupil_effort"].notna().sum() + table["pupil_6"].notna().sum()), "with pupil;",
          len(both), "pupil trials from", both["person"].nunique(), "people")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
