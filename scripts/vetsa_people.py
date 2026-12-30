"""Find and read the VETSA variables (ICPSR 38836). Rules: docs/analysis_plan_superdataset_v2.md, part B.

python scripts/vetsa_people.py --vetsa "<folder>" --find     list matching variable NAMES and LABELS, no values
python scripts/vetsa_people.py --vetsa "<folder>" --map docs/vetsa_variables.json     check the filled-in list

PRIVATE: VETSA stays on this computer and the drive. Never put rows in git, a chat, Colab or an email.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "VETSA"
MUST_HAVE = ("person", "pair", "mci", "pupil_3", "pupil_6", "pupil_9")  # the plan's stop rule
NUMBERS = ("age", "education", "apoe4_copies", "animals_60s", "words_learned", "words_recalled", "trails_a_s",
           "trails_b_s", "span_forward", "span_backward", "pupil_3", "pupil_6", "pupil_9", "pupil_start",
           "plasma_ptau217")
TOPICS = {
    "pupil": r"pupil|dilat|^pup", "MCI / diagnosis": r"mci|mild cog|impairment|cogstat|diagnos.*cogn",
    "APOE": r"apo[- ]?e|e4", "tau": r"p-?tau|\btau\b|ptau|nfl|simoa|a?beta ?4[02]",
    "twin pair": r"\bcid\b|twin|pair|zygos|case ?id|caseid|vetsaid|family", "age and school": r"^age|educ",
    "animals": r"animal|categor.*fluen", "word list": r"cvlt|word list|long delay|list a", "trails": r"trail",
    "digit span": r"digit span.*(max|total)|^ds[fb](max|tot)"}

MISSING = re.compile(r"missing|refus|not admin|not avail|not test", re.I)


def tables(folder):
    """{path: {variable: label}} of every Stata or tab file, without loading the rows."""
    out = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.name.startswith("._"):
            continue
        if path.suffix.lower() == ".dta":
            with pd.io.stata.StataReader(path) as r:
                out[path] = r.variable_labels()
        elif path.suffix.lower() == ".tsv":
            out[path] = dict.fromkeys(pd.read_csv(path, sep="\t", nrows=0).columns, "")
    if not out:
        raise SystemExit("No Stata (.dta) or tab (.tsv) file here. Download the Stata version: it holds the labels.")
    return out


def find(folder):
    found = tables(folder)
    print(len(found), "data files,", sum(map(len, found.values())), "variables")
    for topic, pattern in TOPICS.items():
        print(f"\n## {topic}")
        hits = [f"{path.name} | {name} | {label}" for path, labels in found.items() for name, label in labels.items()
                if re.search(pattern, name, re.I) or re.search(pattern, label, re.I)]
        print("\n".join(hits) or "NOT FOUND")


def read_column(path, person, name, missing):
    """One column by person. Codes labelled as missing in the file, or listed in the map, become blank."""
    columns = list(dict.fromkeys([person, name]))
    if path.suffix.lower() == ".dta":
        t = pd.read_stata(path, columns=columns, convert_categoricals=False)
        try:
            labels = pd.read_stata(path, columns=columns)[name].astype(str)
        except ValueError:  # two codes share one label, so pandas can't show them
            raise SystemExit(f"{name}: list its missing codes under \"missing\" and use the .tsv version of the file.")
        t.loc[labels.str.contains(MISSING).to_numpy(), name] = np.nan if name != person else None
    else:
        t = pd.read_csv(path, sep="\t", usecols=columns, low_memory=False)
    if t[person].duplicated().any():
        raise SystemExit(f"{path.name}: a person appears twice.")
    v = t[name] if name == person else pd.to_numeric(t[name], errors="coerce")
    return pd.Series(v.where(~v.isin(missing)).to_numpy(), index=t[person].astype(str).to_numpy())


def build(folder, mapping):
    """One row per man of wave 2. The MCI group is VETSA's own; none is ever worked out here."""
    m = json.loads(Path(mapping).read_text())
    empty = [k for k in MUST_HAVE if not m["variables"].get(k)]
    if empty:
        raise SystemExit(f"STOP RULE: VETSA has no variable for {empty}. Part B doesn't start. Ask VETSA for it.")
    paths = {p.name: p for p in tables(folder)}
    person = m["variables"]["person"]["name"]

    def column(key):
        spec = m["variables"].get(key)
        if not spec:
            return None
        return read_column(paths[spec["file"]], spec.get("person", person), spec["name"], spec.get("missing", []))

    mci, pair = column("mci"), column("pair")
    groups = {float(k): v for k, v in m["mci_codes"].items()}
    if not set(groups.values()) <= {"healthy", "MCI", "leave out"}:
        raise SystemExit("mci_codes may only say healthy, MCI or leave out.")
    unknown = set(mci.dropna()) - set(groups)
    if unknown:
        raise SystemExit(f"MCI codes not in the list: {unknown}")
    t = pd.DataFrame({"diagnosis": mci.map(groups), "pair": pair.reindex(mci.index)})
    memory = {float(k) for k in m.get("memory_type_codes", [])}
    t["memory_type"] = mci.isin(memory).astype(int)
    for key in NUMBERS:
        v = column(key)
        t[key] = np.nan if v is None else v.reindex(t.index).astype(float)
    later = column("mci_wave3")
    t["mci_wave3"] = np.nan
    if later is not None:
        codes = {float(k): v for k, v in m.get("mci_wave3_codes", m["mci_codes"]).items()}
        t["mci_wave3"] = later.map(codes).map({"healthy": 0.0, "MCI": 1.0}).reindex(t.index)
    t = t[t["diagnosis"].isin(["healthy", "MCI"]) & t[["pupil_3", "pupil_6", "pupil_9"]].notna().any(axis=1)]
    if t["pair"].isna().any():
        raise SystemExit("A man has no twin pair number.")
    if t["pair"].value_counts().max() > 2:
        raise SystemExit("More than two men share a pair number. Wrong variable?")
    if t["pair"].nunique() == len(t):
        raise SystemExit("No two men share a pair number. Wrong variable?")
    t["person_id"] = "vetsa:" + t.index
    t["pair"] = "vetsa-pair:" + t["pair"].astype(str)
    return t.reset_index(drop=True).assign(source=SOURCE, task="spoken digit span", age_group="older", sex="m",
                                           pupil_effort=np.nan, contrast="pupil at 3, 6 and 9 digits")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--vetsa", type=Path, required=True)
    a.add_argument("--find", action="store_true")
    a.add_argument("--map", type=Path)
    a = a.parse_args()
    if a.find:
        find(a.vetsa)
    if a.map:
        t = build(a.vetsa, a.map)
        print(t["diagnosis"].value_counts().to_string(), "\npairs:", t["pair"].nunique())
        print("People with a value:\n", t[list(NUMBERS)].notna().sum().to_string(), sep="")
