"""Check superdataset v2. Prints PASS or FAIL; group counts only. Never edit this file to make a check pass.

python scripts/check_superdataset_v2.py --v1 data/superdataset --data data/superdataset_v2 --repo .
    [--bachman "<folder>"] [--vetsa "<folder>" --vetsa-map docs/vetsa_variables.json]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import check_superdataset as v1_checks
from check_superdataset import check

EXACT = {"float_precision": "round_trip", "low_memory": False}


def same(a, b):
    """Every value identical, blanks included."""
    return len(a) == len(b) and all(
        (a[c].reset_index(drop=True).eq(b[c].reset_index(drop=True))
         | (a[c].reset_index(drop=True).isna() & b[c].reset_index(drop=True).isna())).all() for c in a.columns)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--v1", type=Path, default=Path("data/superdataset"))
    a.add_argument("--data", type=Path, default=Path("data/superdataset_v2"))
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--bachman", type=Path)
    a.add_argument("--vetsa", type=Path)
    a.add_argument("--vetsa-map", type=Path)
    a = a.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    old = pd.read_csv(a.v1 / "PRIVATE_superdataset_people.csv", **EXACT)
    new = pd.read_csv(a.data / "PRIVATE_superdataset_v2_people.csv", **EXACT)
    t_old = pd.read_parquet(a.v1 / "superdataset_trials.parquet")
    t_new = pd.read_parquet(a.data / "superdataset_v2_trials.parquet")
    visits = [pd.read_csv(p, **EXACT) for p in (a.v1 / "PRIVATE_superdataset_adni_visits.csv",
                                                         a.data / "PRIVATE_superdataset_v2_adni_visits.csv")]
    check("v1 has its 2,871 people and 80,377 trials", (len(old), len(t_old)) == (2871, 80377))
    check("v1 people are in v2 with every value and fold unchanged", same(old, new.iloc[:len(old)][old.columns]))
    check("v1 trials are in v2 with every value and fold unchanged", same(t_old, t_new.iloc[:len(t_old)]))
    check("ADNI visits unchanged", same(visits[0], visits[1][visits[0].columns]))
    check("each person appears once", new["person_id"].is_unique)
    check("each person's trials are in one fold", t_new.groupby("person")["fold"].nunique().max() == 1)
    check("folds are 0 to 4", set(new["fold"]) == set(t_new["fold"]) == set(range(5)))
    added = new.iloc[len(old):]
    check("only the datasets that were given were added", set(added["source"]) == {
        s for s, given in (("Bachman 2023 (OSF m46q8)", a.bachman), ("VETSA", a.vetsa)) if given}, sorted(set(added["source"])))

    if a.bachman:
        import bachman_trials
        from build_superdataset_v2 import bachman_parts
        from pupilad.combined.model import split_people
        t, p = t_new[t_new["dataset"] == "bachman"], added[added["source"].str.startswith("Bachman")]
        check("the same Bachman people in both tables", set(t["person"]) == set(p["person_id"]), len(p))
        source = bachman_trials.behaviour(a.bachman)
        key = pd.MultiIndex.from_arrays([t["person"].str.split(":").str[1], t["trial"] // 100000,
                                         t["trial"] % 100000 // 1000, t["trial"] % 1000])
        raw = source.reindex(key)
        check("every trial is a non-target 0-back or 2-back trial in the task files, with the right label",
              bool((raw["target"] == 0).all() and (raw["load"].to_numpy() == 2 * t["y"].to_numpy()).all()))
        check("no practice run", bool((t["trial"] // 100000).between(1, 3).all()))
        who = bachman_trials.people(a.bachman)
        check("nobody the authors excluded", bool(who.loc[t["person"].str.split(":").str[1].unique(), "use"].all()))
        counts = t.groupby(["person", "y"]).size().unstack(fill_value=0)
        check("at least 5 trials of each kind per person", bool((counts.min(axis=1) >= 5).all()))
        every = bachman_parts(a.bachman, 4)[0]
        locked = set(split_people(every))
        check("20% of Bachman people locked, none of them in v2", not locked & set(t["person"])
              and abs(len(locked) / every["person"].nunique() - 0.2) < 0.05, f"{len(locked)} locked")
        check("Bachman people don't train the diagnosis", set(p["used_for"]) == {"description"})

    if a.vetsa:
        import vetsa_people
        v = added[added["source"] == "VETSA"].copy()
        source = vetsa_people.build(a.vetsa, a.vetsa_map).set_index("person_id")
        mine = source.loc[v["person_id"]]
        number = [*vetsa_people.NUMBERS, "mci_wave3", "memory_type"]
        gap = (v[number].astype(float).to_numpy() - mine[number].astype(float).to_numpy())
        check("every VETSA value equals the source file", bool(np.nanmax(np.abs(gap), initial=0) < 1e-6
              and (v[number].isna().to_numpy() == mine[number].isna().to_numpy()).all()
              and (v["diagnosis"].to_numpy() == mine["diagnosis"].to_numpy()).all()))
        check("twins are always in one fold", v.groupby("pair")["fold"].nunique().max() == 1)
        out = source[~source.index.isin(v["person_id"])]
        check("no locked man has a twin in v2", not set(out["pair"]) & set(v["pair"]), f"{len(out)} locked")
        check("20% locked, with the same share of MCI", abs(len(out) / len(source) - 0.2) < 0.03
              and abs((out["diagnosis"] == "MCI").mean() - (v["diagnosis"] == "MCI").mean()) < 0.04)

    v1_checks.git_checks(a.repo, a.data)
    if a.data.resolve().is_relative_to(a.repo.resolve()):
        import subprocess
        for f in ("PRIVATE_superdataset_v2_people.csv", "PRIVATE_locked_v2_people.csv"):
            name = str(a.data.resolve().relative_to(a.repo.resolve()) / f)
            check(f"git ignores {f}", subprocess.run(["git", "-C", str(a.repo), "check-ignore", name],
                                                      capture_output=True).returncode == 0)
    check("the locked v2 people have not been scored", not (a.repo / "results/superdataset_v2/final_test.json").exists())
    print("ALL CHECKS PASSED" if not v1_checks.failed else f"{v1_checks.failed} CHECK(S) FAILED. Stop and tell Aarush.")
    raise SystemExit(v1_checks.failed > 0)


if __name__ == "__main__":
    main()
