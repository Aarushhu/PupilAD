"""Build the PupilAD superdataset. Needs build_linked_dataset.py in the same folder.

python build_superdataset.py --drive "<Aarush PupilAD Dataset>" --repo . --out <any folder>
Everything is read from the drive, ADNI included. The output is about 10 MB in total.

Writes  PRIVATE_superdataset_people.csv   one row per person (holds ADNI rows: never share or commit)
        PRIVATE_superdataset_adni_visits.csv  every ADNI visit of the same people, for training only
        superdataset_trials.parquet       one row per pupil trial
Original values are not changed, nothing is filled in, and locked test people are left out.
With --locked it writes ONLY the locked people, for the one final test.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from build_linked_dataset import COLUMNS, build

EXTRA = ["education", "animals_60s", "words_learned", "words_recalled", "trails_a_s", "trails_b_s",
         "plasma_ptau217", "apoe4_copies", "complete_adni"]
FLAG_SOURCES = ("ADNI", "El Haj 2022")  # the only sources with both patients and healthy people
MEMORY_SOURCES = ("El Haj 2022", "ds003838", "ds008302", "N-back (OSF eacu5)")
LEARNING = [f"AVTOT{i}" for i in range(1, 6)]


def adni_people(adni, locked=False, every_visit=False):
    """People with a diagnosis within 90 days of at least one task score: one visit each, or every visit."""
    from pupilad.adni.loaders import (load_birth_dates, load_diagnosis_visits, load_fujirebio_ptau217,
                                      load_score_visits, nearest_visit, read_adni_table)
    from pupilad.battery_screen import load_people, split
    complete = load_people(adni)
    development, test = split(complete)
    wanted = {"CATANIMSC": "animals_60s", "AVDEL30MIN": "words_recalled", "TRAASCOR": "trails_a_s",
              "TRABSCOR": "trails_b_s", "DSPANFLTH": "span_forward", "DSPANBLTH": "span_backward"}
    t = read_adni_table("NEUROBAT.csv", ["RID", "VISDATE", *wanted, *LEARNING], adni)
    for c in [*wanted, *LEARNING]:
        v = pd.to_numeric(t[c], errors="coerce")
        t[c] = v.where(v >= 0)
    t["words_learned"] = t[LEARNING].sum(axis=1, min_count=5)
    t["date"] = pd.to_datetime(t["VISDATE"], errors="coerce")
    t = t.rename(columns=wanted).dropna(subset=["date"])
    scores = [*wanted.values(), "words_learned"]
    t["n_scores"] = t[scores].notna().sum(axis=1)
    t = t[t["n_scores"] > 0].merge(load_diagnosis_visits(adni).rename(columns={"date": "dx_date"}), on="RID")
    t["gap"] = (t["dx_date"] - t["date"]).dt.days.abs()
    t = t[t["gap"] <= 90]
    t = t.sort_values(["RID", "date", "gap", "n_scores"], ascending=[True, True, True, False])
    t = t.drop_duplicates(["RID", "date"])
    # People with every test keep the visit already used in the project; others get their fullest first visit.
    chosen = complete["date"].reindex(t["RID"]).to_numpy()
    t["project_visit"] = t["date"].to_numpy() == chosen
    if not every_visit:
        t = t[t["project_visit"] | ~t["RID"].isin(complete.index)]
        t = t.sort_values(["RID", "n_scores", "date"], ascending=[True, False, True]).groupby("RID").head(1)
    t = t.set_index("RID")
    t = t[t.index.isin(test.index)] if locked else t[~t.index.isin(test.index)]
    who = read_adni_table("PTDEMOG.csv", ["RID", "PTGENDER", "PTEDUCAT"], adni).groupby("RID").first()
    sex = who["PTGENDER"].astype(str).str.strip().map(
        {"Female": "f", "2": "f", "2.0": "f", "Male": "m", "1": "m", "1.0": "m"})
    school = pd.to_numeric(who["PTEDUCAT"], errors="coerce")
    genotype = read_adni_table("APOERES.csv", ["RID", "GENOTYPE"], adni).dropna().groupby("RID")["GENOTYPE"].first()
    mmse = ptau = pd.Series(dtype=float)  # follow-up rows are for training only, which uses neither
    if not every_visit:
        anchors = t["date"].rename_axis("RID").reset_index()
        tau = load_fujirebio_ptau217(adni).rename(columns={"ptau217": "value"})
        mmse = nearest_visit(anchors, load_score_visits("MMSE.csv", "MMSCORE", adni), 90)
        ptau = nearest_visit(anchors, tau, 365)
    out = t[scores].assign(
        person_id="adni:" + t.index.astype(str), source="ADNI", task="paper tests, no pupil", age_group="older",
        diagnosis=t["value"].map({"CN": "healthy", "MCI": "MCI", "Dementia": "dementia"}),
        age=(t["date"].to_numpy() - load_birth_dates(adni).reindex(t.index)).dt.days / 365.25, sex=sex.reindex(t.index),
        education=school.where(school >= 0).reindex(t.index), mmse=mmse.reindex(t.index),
        plasma_ptau217=ptau.reindex(t.index),
        apoe4_copies=genotype.astype(str).str.count("4").reindex(t.index),
        score_name="words recalled after 30 min", score=t["words_recalled"],
        complete_adni=t.index.isin(complete.index).astype(int))
    if out["diagnosis"].isna().any():
        raise ValueError("unknown diagnosis label")
    return out.reset_index(drop=True)


def people_table(drive, adni):
    table = pd.concat([build(drive), adni_people(adni)], ignore_index=True)
    table = table.reindex(columns=[*COLUMNS, *EXTRA])
    table["impaired"] = (table["diagnosis"] != "healthy").astype(int)
    flag, memory = table["source"].isin(FLAG_SOURCES), table["source"].isin(MEMORY_SOURCES)
    table["used_for"] = np.select([flag & memory, flag, memory],
                                  ["diagnosis + memory from pupil", "diagnosis", "memory from pupil"], "description")
    strata = table["source"] + table["diagnosis"]
    table["fold"] = -1
    for number, (_, held_out) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(table, strata)):
        table.loc[held_out, "fold"] = number
    if table["person_id"].duplicated().any():
        raise ValueError("a person appears twice")
    return table


def trial_table(drive, locked=False):
    """Pupil trials: the five datasets with the project's folds, plus ds008302 (longer vs shorter lists)."""
    from pupilad.combined.features import FEATURES
    from pupilad.combined.list_length import usable
    from pupilad.combined.model import load_tables, person_folds, split_people
    folder = drive / "11_current_cleaned_data_29_Dec/combined"
    parts = []
    for t in (load_tables(folder), usable(pd.read_parquet(folder / "list_length.parquet"), "whole")):
        t = t[t["person"].isin(split_people(t)) == locked].reset_index(drop=True)
        t["fold"] = -1 if locked else person_folds(t)
        parts.append(t[["dataset", "person", "group", "trial", "y", "fold", *FEATURES]])
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--drive", type=Path, required=True)
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--out", type=Path, default=Path("data/superdataset"))
    a.add_argument("--adni", type=Path, help="folder with the ADNI tables (default: 01_ADNI on the drive)")
    a.add_argument("--locked", action="store_true", help="write only the locked people, for the final test")
    a = a.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    a.out.mkdir(parents=True, exist_ok=True)
    adni = a.adni or a.drive / "01_ADNI"
    if a.locked:
        adni_people(adni, locked=True).reindex(columns=[*COLUMNS, *EXTRA]).assign(
            impaired=lambda t: (t["diagnosis"] != "healthy").astype(int)
        ).to_csv(a.out / "PRIVATE_locked_people.csv", index=False)
        trial_table(a.drive, locked=True).to_parquet(a.out / "locked_trials.parquet", index=False)
        print("Locked people written. Score them once.")
        raise SystemExit
    people, trials = people_table(a.drive, adni), trial_table(a.drive)
    visits = adni_people(adni, every_visit=True)
    visits["fold"] = visits["person_id"].map(people.set_index("person_id")["fold"])  # a person stays in one fold
    visits["impaired"] = (visits["diagnosis"] != "healthy").astype(int)
    visits = visits[visits["fold"].notna()].reindex(columns=people.columns.drop("used_for"))
    people.to_csv(a.out / "PRIVATE_superdataset_people.csv", index=False)
    visits.to_csv(a.out / "PRIVATE_superdataset_adni_visits.csv", index=False)
    trials.to_parquet(a.out / "superdataset_trials.parquet", index=False)
    print(people.groupby(["used_for", "source", "diagnosis"]).size().to_string())
    print(len(visits), "ADNI visits of", visits["person_id"].nunique(), "people")
    print(len(people), "people;", len(trials), "pupil trials from", trials["person"].nunique(), "people")
