"""Read the Bachman 2023 n-back data (OSF m46q8). Rules: docs/analysis_plan_superdataset_v2.md, part A.

python scripts/bachman_trials.py --raw "<folder with rawdata>" --repo .
prints the checks that come BEFORE any scoring: people, exclusions, trial timing and the pupil unit.
It never prints pupil size by load. The file layout is from the authors' handgrip-WM code on GitHub.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATASET, SOURCE = "bachman", "Bachman 2023 (OSF m46q8)"
WINDOW_S, BASELINE_S = 2.0, 1.0  # the project's n-back window; the plan's last second before a block
NAME = re.compile(r"(sub-[A-Za-z0-9]+).*task-nback_run-0*([123])_(et|beh)\.tsv(\.gz)?$")  # run 0 is practice
EYE = ["event", "block", "trial", "time", "diameter_left", "diameter_right", "pupil_confidence"]
QUIET = ("rest", "initial_fixation")


def root(raw):
    found = sorted(Path(raw).rglob("participants.tsv"))
    if len(found) != 1:
        raise SystemExit(f"Expected one participants.tsv under {raw}, found {len(found)}.")
    return found[0].parent


def runs(raw, kind):
    """{(person, run): path}. macOS copies that start with ._ are skipped."""
    out = {}
    for path in sorted(root(raw).rglob("*task-nback_run-*")):
        m = NAME.search(path.name)
        if m and m[3] == kind and not path.name.startswith("._"):
            if (m[1], int(m[2])) in out:
                raise SystemExit(f"Two files for {m[1]} run {m[2]}.")
            out[(m[1], int(m[2]))] = path
    if not out:
        raise SystemExit(f"No n-back '{kind}' files under {raw}. Is the archive unzipped?")
    return out


def people(raw):
    folder = root(raw)
    t = pd.read_csv(folder / "participants.tsv", sep="\t", na_values="n/a")
    t = t.rename(columns={"participant_id": "label_subject"}).set_index("label_subject")
    if not t.index.is_unique or not set(t["age_group"].dropna()) <= {"YA", "OA"}:
        raise SystemExit("participants.tsv isn't in the expected format.")
    t["group"] = t["group"].astype(str).str.lower()
    t["age_group"] = t["age_group"].map({"YA": "young", "OA": "older"})
    for c in ("exclude_overall", "exclude_nback", "has_eyetracking"):
        if c not in t:
            raise SystemExit(f"participants.tsv has no {c} column. Stop and check the file.")
    t["use"] = ~((t["exclude_overall"] == 1) | (t["exclude_nback"] == 1) | (t["has_eyetracking"] == 0))
    mmse = pd.read_csv(folder / "phenotype/MMSE.tsv", sep="\t", na_values="n/a")
    mmse = mmse.rename(columns={"participant_id": "label_subject"}).set_index("label_subject")["MMSE"]
    t["mmse"] = pd.to_numeric(mmse, errors="coerce").reindex(t.index)
    return t


def behaviour(raw):
    parts = []
    for (person, run), path in runs(raw, "beh").items():
        parts.append(pd.read_csv(path, sep="\t", na_values="n/a").assign(person=person, run=run))
    t = pd.concat(parts, ignore_index=True)
    condition = t["condition"].astype(str).str.extract(r"(\d)")[0]
    t["load"], t["target"] = pd.to_numeric(condition), pd.to_numeric(t["target"])
    if not set(t["load"].dropna()) <= {0, 1, 2, 3} or not set(t["target"].dropna()) <= {0, 1}:
        raise SystemExit("Unknown condition or target codes.")
    if t.duplicated(["person", "run", "block", "trial"]).any():
        raise SystemExit("A trial appears twice in the task files.")
    return t.set_index(["person", "run", "block", "trial"])[["load", "target"]]


def read_eye(path):
    t = pd.read_csv(path, sep="\t", usecols=EYE, na_values="n/a").dropna(subset=["time"])
    t = t.sort_values("time", kind="stable")
    return t[t["time"].diff().fillna(1) > 0].reset_index(drop=True)


def segments(eye):
    """One row per stretch of one event: event, block, trial, start, end."""
    key = eye[["event", "block", "trial"]].astype(object)
    key = key.where(key.notna(), -1)
    number = (key != key.shift()).any(axis=1).cumsum()
    g = eye.groupby(number)
    return pd.DataFrame({"event": g["event"].first(), "block": g["block"].first(), "trial": g["trial"].first(),
                         "start": g["time"].first(), "end": g["time"].last()}).reset_index(drop=True)


def baselines(seg):
    """For each block, the last second of the rest or fixation screen nearest before its first trial."""
    out = {}
    quiet = seg[seg["event"].isin(QUIET)]
    for block, t in seg[seg["event"] == "trial"].groupby("block"):
        first = t["start"].min()
        before = quiet[quiet["end"] <= first]
        if len(before):
            q = before.iloc[-1]
            out[int(block)] = {"start": max(q["start"], q["end"] - BASELINE_S), "end": q["end"], "kind": q["event"],
                               "length": q["end"] - q["start"], "gap": first - q["end"]}
    return out


def run_rows(person, group, run, path, trials, scale):
    from pupilad.combined.features import trial_course
    from pupilad.combined.sources import clean_both_eyes, table_row
    eye = read_eye(path)
    seg = segments(eye)
    base = baselines(seg)
    good = eye["pupil_confidence"].to_numpy() != 0
    signal = clean_both_eyes(eye["time"].to_numpy(float), [
        (eye[c].to_numpy(float) * scale, good & np.isfinite(eye[c].to_numpy(float)))
        for c in ("diameter_left", "diameter_right")])
    rows = []
    for s in seg[seg["event"] == "trial"].drop_duplicates(["block", "trial"]).itertuples():
        key = (person, run, int(s.block), int(s.trial))
        if key not in trials.index or int(s.block) not in base:
            continue
        load, target = trials.loc[key]
        if load not in (0, 2) or target != 0:
            continue  # plan: 2-back against 0-back, non-target trials only
        b = base[int(s.block)]
        course, kept = trial_course(signal, s.start, s.start + WINDOW_S, b["start"], b["end"])
        rows.append(table_row(DATASET, person, group, run * 100000 + int(s.block) * 1000 + int(s.trial),
                              load == 2, kept, course))
    return rows


def pupil_scale(paths):
    """1 if the sizes are in mm. Otherwise one number per person that puts their median at 4, so the shared
    1.5-9 limits become 0.4-2.3 times their own median. The features are z-scored in each person anyway."""
    v = np.concatenate([read_eye(p).query("pupil_confidence != 0")[["diameter_left", "diameter_right"]]
                        .to_numpy(float).ravel() for p in paths])
    v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return np.nan
    middle = float(np.median(v))
    return 1.0 if 1.5 <= middle <= 9 else 4.0 / middle


def extract(raw, jobs=4):
    """Every non-target 0-back and 2-back trial of the people who may be used, with `kept`."""
    from joblib import Parallel, delayed
    who, trials, eye = people(raw), behaviour(raw), runs(raw, "et")
    use = [p for p in who.index[who["use"]] if any(k[0] == p for k in eye)]

    def one(p):
        mine = {k[1]: v for k, v in eye.items() if k[0] == p}
        scale = pupil_scale(mine.values())
        if not np.isfinite(scale):
            return [], scale
        rows = []
        for run, path in mine.items():
            rows += run_rows(p, who.loc[p, "age_group"], run, path, trials, scale)
        return rows, scale

    done = Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(p) for p in use)
    table = pd.DataFrame([r for rows, _ in done for r in rows])
    return table, {f"{DATASET}:{p}": s for p, (_, s) in zip(use, done)}


def report(raw):
    who, trials, eye = people(raw), behaviour(raw), runs(raw, "et")
    folders = {p.name for p in root(raw).glob("sub-*") if p.is_dir()}
    print(len(folders), "person folders;", len(who), "rows in participants.tsv;",
          "only in folders:", sorted(folders - set(who.index)), "; only in the table:", sorted(set(who.index) - folders))
    print(who.groupby(["age_group", "group"])[["exclude_overall", "exclude_nback", "has_eyetracking", "use"]].sum().to_string())
    print("Columns:", list(who.columns))
    print("Trials by load and target:\n", trials.groupby(["load", "target"]).size().unstack().to_string(), sep="")
    rows, base, medians, unmatched = [], [], [], 0
    for (person, run), path in eye.items():
        e = read_eye(path)
        seg = segments(e)
        t = seg[seg["event"] == "trial"]
        rows.append(pd.DataFrame({"event": seg["event"], "seconds": seg["end"] - seg["start"]}))
        onset = t.groupby("block")["start"].diff().dropna()
        rows.append(pd.DataFrame({"event": "trial onset to next onset", "seconds": onset}))
        base += list(baselines(seg).values())
        unmatched += sum((person, run, int(b), int(n)) not in trials.index for b, n in zip(t["block"], t["trial"]))
        v = e.loc[e["pupil_confidence"] != 0, "diameter_left"]
        medians.append(v.median())
    print("Seconds per event:\n", pd.concat(rows).groupby("event")["seconds"].describe(
        percentiles=[.05, .5, .95]).round(3).to_string(), sep="")
    base = pd.DataFrame(base)
    print("Baseline screen before each block:\n", base.groupby("kind")[["length", "gap"]].describe().round(2).T.to_string(), sep="")
    print("Eye-file trials with no row in the task files:", unmatched)
    print("Median recorded pupil size, all conditions together: "
          f"{np.nanmedian(medians):.2f} (range {np.nanmin(medians):.2f} to {np.nanmax(medians):.2f}); 1.5 to 9 means mm")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--raw", type=Path, required=True)
    a.add_argument("--repo", type=Path, default=Path("."))
    a = a.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    report(a.raw)
