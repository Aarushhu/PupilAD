"""Check the superdataset and the training results. Prints PASS or FAIL for each line; group counts only.

python scripts/check_superdataset.py --data <superdataset folder> --drive <drive folder> --repo . [--results results/superdataset]
Exit code 0 only if every check passes. Never edit this file to make a check pass.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {seen}")


def near(name, value, expected, tolerance):
    check(f"{name}: expected {expected} +/- {tolerance}", abs(value - expected) <= tolerance, f"got {value:.4f}")


def data_checks(data, drive, repo):
    people = pd.read_csv(data / "PRIVATE_superdataset_people.csv", low_memory=False)
    visits = pd.read_csv(data / "PRIVATE_superdataset_adni_visits.csv", low_memory=False)
    trials = pd.read_parquet(data / "superdataset_trials.parquet")
    adni = people[people["source"] == "ADNI"]
    check("2,871 people", len(people) == 2871, len(people))
    check("476 people with a pupil value", people["pupil_effort"].notna().sum() == 476)
    check("ADNI: 957 normal, 1,059 MCI, 379 dementia",
          adni["diagnosis"].value_counts().to_dict() == {"MCI": 1059, "healthy": 957, "dementia": 379})
    check("ADNI people have no pupil value", adni["pupil_effort"].isna().all())
    check("each person appears once", people["person_id"].is_unique)
    check("9,519 visits of 2,395 people", (len(visits), visits["person_id"].nunique()) == (9519, 2395))
    check("80,377 trials of 393 people", (len(trials), trials["person"].nunique()) == (80377, 393))
    fold = visits["person_id"].map(people.set_index("person_id")["fold"])
    check("a person's visits are all in that person's fold", bool((fold == visits["fold"]).all()))
    check("a person's trials are all in one fold", trials.groupby("person")["fold"].nunique().max() == 1)
    check("folds are 0 to 4", set(people["fold"]) == set(trials["fold"]) == set(range(5)))

    # Values were not changed: compare with the source tables.
    raw = pd.read_csv(drive / "01_ADNI/NEUROBAT.csv", usecols=["RID", "CATANIMSC"], low_memory=False)
    raw["CATANIMSC"] = pd.to_numeric(raw["CATANIMSC"], errors="coerce")
    known = set(raw.dropna().itertuples(index=False, name=None))
    rid = adni["person_id"].str.split(":").str[1].astype(int)
    mine = pd.DataFrame({"r": rid, "v": adni["animals_60s"]}).dropna()
    check("every ADNI animal score is in the source table", all((r, v) in known for r, v in zip(mine["r"], mine["v"])))
    haj = people[people["source"] == "El Haj 2022"]
    near("El Haj pupil AUC", roc_auc_score(haj["impaired"], -haj["pupil_effort"]), 0.8194, 0.0005)

    from pupilad.battery_screen import load_people, split
    from pupilad.ds003838.split import LOCKED_TEST_PEOPLE
    locked = {f"adni:{r}" for r in split(load_people(drive / "01_ADNI"))[1].index}
    check("598 locked ADNI people, none in the data",
          len(locked) == 598 and not locked & (set(people["person_id"]) | set(visits["person_id"])), len(locked))
    check("no locked ds003838 person in the data",
          not {f"digit_span:{p}" for p in LOCKED_TEST_PEOPLE} & set(trials["person"])
          and not {f"ds003838:{p}" for p in LOCKED_TEST_PEOPLE} & set(people["person_id"]))


def result_checks(folder):
    effort = json.loads((folder / "effort.json").read_text())
    flag = json.loads((folder / "flag.json").read_text())
    five = {k: v["5_trials"]["mean_auc_five"] for k, v in effort["models"].items()}
    near("effort, one logistic model", five["logistic_shared"], 0.716, 0.003)
    near("effort, one logistic model per task", five["logistic_per_task"], 0.772, 0.003)
    near("effort network", five["network"], 0.778, 0.010)
    auc = {k: v["impaired_vs_normal"]["auc"] for k, v in flag["adni"].items()}
    near("flag, logistic model", auc["logistic"], 0.854, 0.003)
    near("flag network", auc["network"], 0.859, 0.010)
    near("El Haj, network with pupil", flag["el_haj"]["network"]["auc"], 0.877, 0.040)
    near("El Haj, network without pupil", flag["el_haj"]["network_no_pupil"]["auc"], 0.856, 0.040)
    check("15 best epochs for each network", len(effort["best_epochs"]) == len(flag["best_epochs"]) == 15)


def git_checks(repo, data):
    def git(*words):
        return subprocess.run(["git", "-C", str(repo), *words], capture_output=True, text=True)

    listing = git("ls-files", "--cached")
    tracked = listing.stdout.splitlines()
    check("git answered", listing.returncode == 0 and len(tracked) > 0, listing.stderr.strip()[:80])
    bad = [f for f in tracked if "PRIVATE" in f or f.endswith(".pt") or f.startswith("data/")]
    check("no private file, trained network or data folder is in git", not bad, bad[:3])
    if data.resolve().is_relative_to(repo.resolve()):
        name = str(data.resolve().relative_to(repo.resolve()) / "PRIVATE_superdataset_people.csv")
        check("git ignores the superdataset folder", git("check-ignore", name).returncode == 0)
    check("the locked people have not been scored", not (repo / "results/superdataset/final_test.json").exists())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--drive", type=Path, required=True)
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--results", type=Path)
    a = a.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    data_checks(a.data, a.drive, a.repo)
    if a.results:
        result_checks(a.results)
    git_checks(a.repo, a.data)
    print("ALL CHECKS PASSED" if not failed else f"{failed} CHECK(S) FAILED. Stop and tell Aarush.")
    raise SystemExit(failed > 0)
