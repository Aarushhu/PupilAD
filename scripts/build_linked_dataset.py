"""Build PupilAD Linked v1: one row per real person, pupil effort and ability from the SAME person.

python build_linked_dataset.py --drive "<Aarush PupilAD Dataset>" --repo "<PupilAD repo>" --out <folder>
Add --adni to also write PRIVATE_pupilad_linked_with_adni.csv, which adds the ADNI people (task scores, MMSE,
diagnosis, APOE4, tau; no pupil). That file is PRIVATE under the ADNI agreement: keep it on this computer, never in git, a chat or an email.

Nobody is matched to somebody else and nothing is filled in. Locked test people are left out.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

COLUMNS = ["person_id", "source", "task", "diagnosis", "age", "age_group", "sex", "pupil_easy", "pupil_hard",
           "pupil_effort", "pupil_unit", "pupil_effort_z", "n_trials", "baseline_mm", "score_name", "score",
           "score_z", "mmse", "span_forward", "span_backward", "reaction_time_ms", "lc_activity", "contrast"]


def from_trials(trials, easy, hard, value, person="person"):
    """Mean response to easy and hard trials, and their difference, for each person."""
    out = pd.DataFrame({
        "pupil_easy": trials[easy].groupby(person)[value].mean(),
        "pupil_hard": trials[hard].groupby(person)[value].mean(),
        "n_trials": trials.groupby(person).size(),
    })
    out["pupil_effort"] = out["pupil_hard"] - out["pupil_easy"]
    return out


def d_prime(b):
    """Log-linear corrected d-prime from the authors' corrected hits and false alarms (`hit`, `fa`).

    Many key presses were logged one trial late. The authors repaired this in `response2`, which `hit` and
    `fa` use. `acc_corrected` is NOT repaired, in spite of its name. Trials with no response are left out.
    """
    hits, alarms = (b.groupby("subject")[c].agg(["sum", "count"]) for c in ("hit", "fa"))
    rate = [(t["sum"] + 0.5) / (t["count"] + 1) for t in (hits, alarms)]
    return pd.Series(norm.ppf(rate[0]) - norm.ppf(rate[1]), index=hits.index)


def el_haj(drive):
    from pupilad.patient_pilot import load
    t = load(drive / "03_mild_AD_digit_span" / "2021-4568.a1.xlsx")
    return pd.DataFrame({
        "person_id": [f"elhaj:{i + 1:02d}" for i in range(len(t))], "source": "El Haj 2022", "task": "digit span",
        "diagnosis": t["ad"].map({1: "mild AD", 0: "healthy"}), "age_group": "older",
        "pupil_easy": t["counting_mm"], "pupil_hard": t["backward_mm"], "pupil_effort": t["rise_backward"],
        "pupil_unit": "mm", "score_name": "backward span", "score": t["span_backward"], "mmse": t["mmse"],
        "span_forward": t["span_forward"], "span_backward": t["span_backward"],
        "contrast": "backward span minus counting aloud"})


def ds003838(clean):
    from pupilad.ds003838.split import LOCKED_TEST_PEOPLE
    t = pd.read_csv(clean / "ds003838/derived/subject_features.csv")
    t = t[~t["subject"].isin(LOCKED_TEST_PEOPLE)]
    effort = t[[f"mem_minus_ctrl_sequence_mean_{n}" for n in (5, 9, 13)]].mean(axis=1, skipna=False)
    return pd.DataFrame({
        "person_id": "ds003838:" + t["subject"], "source": "ds003838", "task": "digit span", "diagnosis": "healthy",
        "age": t["age"], "age_group": "young", "pupil_effort": effort, "pupil_unit": "mm",
        "n_trials": t["n_mem_kept"] + t["n_ctrl_kept"], "baseline_mm": t["mean_baseline_mm"],
        "score_name": "share recalled at 13 digits", "score": t["capacity_partial_score_13"],
        "contrast": "memorize minus listen, mean of 5, 9, 13 digits"})


def ds008302(drive, clean):
    t = pd.read_csv(clean / "combined/pupil_link_people.csv").dropna(subset=["response_mm", "span"])
    who = pd.read_csv(drive / "08_ds008302_digit_span_adaptive/participants.tsv", sep="\t")
    t = t.merge(who, left_on="person", right_on="participant_id", how="left")
    return pd.DataFrame({
        "person_id": "ds008302:" + t["person"], "source": "ds008302", "task": "digit span", "diagnosis": "healthy",
        "age": pd.to_numeric(t["age"], errors="coerce"), "age_group": "young", "sex": t["sex"],
        "pupil_effort": t["response_mm"], "pupil_unit": "mm", "n_trials": t["n_lists"],
        "baseline_mm": t["baseline_mm"], "score_name": "memory span (digits)", "score": t["span"],
        "contrast": "response to 7-digit lists (no easy condition)"})


def from_combined(drive, clean):
    """N-back, both oddballs and Stroop: training people of the five-dataset model only."""
    from pupilad.combined.model import load_tables, split_people
    trials = load_tables(clean / "combined")
    trials = trials[~trials["person"].isin(split_people(trials))]
    trials = trials.assign(response=trials[[f"part_{i}" for i in range(1, 6)]].mean(axis=1))
    out = []

    t = trials[trials["dataset"] == "nback"]
    p = from_trials(t, t["y"] == 0, t["y"] == 1, "response")
    ids = p.index.str.split(":").str[1].astype(int)
    folder = drive / "N-Back-Dataset-eacu5-osfstorage-archive/Data/N-back"
    behaviour = pd.read_csv(folder / "n_back_behavior.csv", encoding="utf-8-sig")
    who = pd.read_csv(folder / "demographics.csv", encoding="utf-8-sig")
    who["subject"] = pd.to_numeric(who["subject"], errors="coerce")
    who = who.dropna(subset=["subject"]).drop_duplicates("subject").set_index("subject")
    out.append(p.assign(source="N-back (OSF eacu5)", task="2-back", diagnosis="healthy", age_group="young",
                        age=pd.to_numeric(who["age"], errors="coerce").reindex(ids).to_numpy(), pupil_unit="mm",
                        score_name="d-prime", score=d_prime(behaviour).reindex(ids).to_numpy(),
                        contrast="target minus non-target"))

    t = trials[trials["dataset"] == "mci"]
    p = from_trials(t, t["y"] == 0, t["y"] == 1, "response")
    raw = pd.read_csv(drive / "04_MCI_oddball/raw_samples_anonymized.csv.gz",
                      usecols=["participant", "trial", "reaction_time"])
    raw = raw.groupby(["participant", "trial"])["reaction_time"].first()
    rt = raw[raw > 0].groupby("participant").median()
    out.append(p.assign(source="MCI oddball (Zenodo)", task="visual oddball", diagnosis="MCI", age_group="older",
                        pupil_unit="mm", reaction_time_ms=rt.reindex(p.index.str.split(":").str[1]).to_numpy(),
                        contrast="target minus distractor"))

    t = trials[trials["dataset"] == "stroop"]
    p = from_trials(t, t["y"] == 0, t["y"] == 1, "response")
    out.append(p.assign(source="Stroop (OSF fxgkd)", task="Stroop", diagnosis="healthy", age_group="young",
                        pupil_unit="mm", contrast="clashing word minus row of Xs"))

    # Auditory oddball: percent change, because its pupil size is in tracker units.
    training = set(trials.loc[trials["dataset"] == "oddball", "person"])
    t = pd.read_csv(clean / "oddball/derived/trials.csv")
    t["person"] = "oddball:" + t["group"] + "-" + t["subject"].astype(str)
    if not training <= set(t["person"]):
        raise ValueError("oddball names differ between the two tables")
    t = t[(t["task"] == "active") & t["kept"].astype(bool) & t["person"].isin(training) & t["stimulus"].notna()]
    p = from_trials(t, t["stimulus"] == "standard", t["stimulus"] != "standard", "pdr_pct")
    rt = 1000 * t[t["rt_s"] > 0].groupby("person")["rt_s"].median()
    out.append(p.assign(source="Auditory oddball (OSF xbcr5)", task="auditory oddball", diagnosis="healthy",
                        age_group=t.groupby("person")["group"].first(), pupil_unit="% of baseline",
                        reaction_time_ms=rt, contrast="rare tone minus standard tone"))
    return pd.concat([o.rename_axis("person_id").reset_index() for o in out], ignore_index=True)


def lee(drive):
    from pupilad.pupil_link import read_lc_table
    folder = drive / "09_ds001242_pupil_and_LC_scans"
    t = read_lc_table(folder / "authors_osf_tables/2018_2_OSF_FinalData.xlsx")
    t = t.dropna(subset=["pupil_shock", "pupil_safe"])
    sex = pd.read_csv(folder / "participants.tsv", sep="\t").set_index("participant_id")["sex"].str.lower()
    return pd.DataFrame({
        "person_id": "ds001242:" + t["person"], "source": "ds001242 (Lee 2018)", "task": "detection",
        "diagnosis": "healthy", "age_group": t["older"].map({1: "older", 0: "young"}),
        "sex": sex.reindex(t["person"]).to_numpy(),
        "pupil_effort": (t["pupil_shock"] + t["pupil_safe"]) / 2, "pupil_unit": "authors' unit",
        "lc_activity": (t["lc_shock"] + t["lc_safe"]) / 2, "contrast": "mean response to both tones"})


def z_against_healthy(table, column):
    out = pd.Series(np.nan, index=table.index)
    for _, part in table.groupby(["source", "age_group"]):
        healthy = part.loc[part["diagnosis"] == "healthy", column].dropna()
        if len(healthy) >= 10:
            out[part.index] = (part[column] - healthy.mean()) / healthy.std(ddof=1)
    return out


def build(drive):
    clean = drive / "11_current_cleaned_data_29_Dec"
    parts = [el_haj(drive), ds003838(clean), ds008302(drive, clean), from_combined(drive, clean), lee(drive)]
    table = pd.concat(parts, ignore_index=True)
    table["sex"] = table["sex"].str.lower()
    table["pupil_effort_z"] = z_against_healthy(table, "pupil_effort")
    table["score_z"] = z_against_healthy(table, "score")
    if table["person_id"].duplicated().any() or table["pupil_effort"].isna().any():
        raise ValueError("a person appears twice or has no pupil value")
    return table[COLUMNS]


ADNI_ONLY = ["education", "animals_60s", "words_recalled", "plasma_ptau217", "apoe4_copies"]


def build_adni(adni):
    """ADNI development people in the same columns, plus ADNI_ONLY. Pupil columns stay blank. PRIVATE."""
    from pupilad.adni.loaders import load_fujirebio_ptau217, load_score_visits, nearest_visit, read_adni_table
    from pupilad.battery_screen import load_people, split
    p = split(load_people(adni))[0]
    anchors = p["date"].rename_axis("RID").reset_index()

    def near(file, column, days=90):
        return nearest_visit(anchors, load_score_visits(file, column, adni), days).reindex(p.index)

    genotype = read_adni_table("APOERES.csv", ["RID", "GENOTYPE"], adni).dropna().groupby("RID")["GENOTYPE"].first()
    tau = load_fujirebio_ptau217(adni).rename(columns={"ptau217": "value"})
    out = pd.DataFrame({
        "person_id": "adni:" + p.index.astype(str), "source": "ADNI", "task": "paper tests, no pupil",
        "diagnosis": p["diagnosis"].map({"CN": "healthy", "MCI": "MCI", "Dementia": "dementia"}),
        "age": p["age"], "age_group": "older", "sex": p["female"].map({1: "f", 0: "m"}),
        "score_name": "words recalled after 30 min", "score": p["words_recalled"],
        "mmse": near("MMSE.csv", "MMSCORE"), "span_forward": near("NEUROBAT.csv", "DSPANFLTH"),
        "span_backward": near("NEUROBAT.csv", "DSPANBLTH"), "education": p["education"],
        "animals_60s": p["animals"], "words_recalled": p["words_recalled"],
        "plasma_ptau217": nearest_visit(anchors, tau, 365).reindex(p.index),
        "apoe4_copies": genotype.astype(str).str.count("4").reindex(p.index)}, index=p.index)
    if out["diagnosis"].isna().any():
        raise ValueError("unknown diagnosis label")
    out["score_z"] = z_against_healthy(out, "score")
    return out.reindex(columns=COLUMNS + ADNI_ONLY).reset_index(drop=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--drive", type=Path, required=True)
    a.add_argument("--repo", type=Path, required=True)
    a.add_argument("--out", type=Path, default=Path("."))
    a.add_argument("--adni", action="store_true")
    a = a.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    a.out.mkdir(parents=True, exist_ok=True)
    people = build(a.drive)
    people.round(5).to_csv(a.out / "pupilad_linked_people.csv", index=False)
    print(people.groupby(["source", "diagnosis", "age_group"]).size().to_string())
    print(len(people), "people")
    if a.adni:
        adni = build_adni(a.repo / "data/adni")
        both = pd.concat([people, adni], ignore_index=True)
        both.round(5).to_csv(a.out / "PRIVATE_pupilad_linked_with_adni.csv", index=False)
        print(f"With ADNI (PRIVATE): {len(both)} people, {len(adni)} from ADNI")
        print(adni.drop(columns=["person_id"]).notna().sum().loc[lambda n: n > 0].to_string())
