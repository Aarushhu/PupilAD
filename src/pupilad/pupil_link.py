"""Does the pupil response relate to memory ability and to LC activity, between people?

Rules: docs/analysis_plan_pupil_link.md. `pupilad pupil-link extract` writes one per-person table,
which stays on this computer. `pupilad pupil-link test` writes group statistics only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pupilad.combined.features import trial_course
from pupilad.combined.list_length import BASELINE_S, DIGIT_S, TABLE, read_person, usable
from pupilad.combined.model import split_people
from pupilad.ds003838.split import LOCKED_TEST_PEOPLE
from pupilad.paths import RESULTS_DIR
from pupilad.stats import holm_adjust, partial_spearman_effect, spearman_effect

OUTPUT = RESULTS_DIR / "pupil_link"
PEOPLE = "pupil_link_people.csv"
LIST_LENGTH = 7  # the most common length
MIN_LISTS = 5
LOADS = (5, 9, 13)
# Lee et al. (2018), 2018_2_OSF_FinalData.xlsx: four header rows, then one column per measure.
HEADER_ROWS, GROUP_COLUMN, ID_COLUMN = 4, 2, 1


def memory_span(trials):
    """Mean list length of the blocks from the first drop in length on."""
    lengths = trials.groupby("block")["length"].first().to_numpy(float)
    drops = np.flatnonzero(np.diff(lengths) < 0)
    return float(lengths[drops[0] + 1 :].mean()) if len(drops) else np.nan


def pupil_response(signal, trials, length=LIST_LENGTH):
    """Mean response and baseline of one person's kept lists of one length."""
    rows = []
    for t in trials[trials["length"] == length].to_dict("records"):
        onset = t["first_digit"]
        if not np.isfinite(onset):
            continue
        course, kept = trial_course(
            signal, onset, onset + DIGIT_S * length, onset - BASELINE_S, onset
        )
        if kept:
            before = (signal.times >= onset - BASELINE_S) & (signal.times < onset)
            rows.append((np.nanmean(course), np.nanmean(signal.values[before]), t["block"]))
    lists = np.array(rows).reshape(-1, 3)
    if len(lists) < MIN_LISTS:
        return {"n_lists": len(lists)}
    response = lists[:, 0]
    return {
        "n_lists": len(lists),
        "response_mm": response.mean(),
        "response_odd": response[::2].mean(),
        "response_even": response[1::2].mean(),
        "baseline_mm": lists[:, 1].mean(),
        "position": lists[:, 2].mean() / trials["block"].max(),
    }


def person_row(folder):
    person = read_person(folder)
    if person is None:
        return None
    trials, signal = person
    return {
        "person": Path(folder).name,
        "span": memory_span(trials),
        **pupil_response(signal, trials),
    }


def training_people(table):
    trials = usable(table, "whole")
    names = set(trials["person"]) - set(split_people(trials))
    return sorted(name.split(":")[1] for name in names)


def span_test(people):
    people = people.dropna(subset=["response_mm", "span"])
    r = people["response_odd"].corr(people["response_even"], method="spearman")
    response, span = people["response_mm"], people["span"]
    return {
        "main_adjusted_for_baseline": partial_spearman_effect(response, span, people["baseline_mm"]),
        "check_unadjusted": spearman_effect(response, span),
        "check_adjusted_for_position": partial_spearman_effect(response, span, people["position"]),
        "response_reliability_odd_even": round(float(2 * r / (1 + r)), 3),
        "span_mean_sd": [round(float(span.mean()), 2), round(float(span.std()), 2)],
    }


def digit_span_test(features):
    """ds003838, training people: average effort and the share of digits recalled at 13."""
    people = features[~features["subject"].isin(LOCKED_TEST_PEOPLE)]
    effort = people[[f"mem_minus_ctrl_sequence_mean_{n}" for n in LOADS]].mean(axis=1, skipna=False)
    return partial_spearman_effect(
        effort, people["capacity_partial_score_13"], people["mean_baseline_mm"]
    )


def patient_test(table):
    return partial_spearman_effect(table["rise_backward"], table["span_backward"], table["ad"])


def read_lc_table(path):
    """Pupil change and LC activity of each person (Lee et al., 2018), for the two tones."""
    raw = pd.read_excel(path, header=None)
    # Merged header cells: each name covers the empty cells to its right.
    header = raw.iloc[:HEADER_ROWS].ffill(axis=1).fillna("").astype(str)
    rows = raw[raw[ID_COLUMN].astype(str).str.match(r"sub-\d+$")]
    out = pd.DataFrame({"person": rows[ID_COLUMN], "older": (rows[GROUP_COLUMN] == "OA").astype(int)})
    wanted = {
        "pupil": ((header.iloc[0].str.strip() == "Pupil") & (header.iloc[2] == "Detect ISI"), 1),
        "lc": (header.iloc[0] == "LC ROI", 4),  # left and right, place salient or not
    }
    for measure, (here, expected) in wanted.items():
        for tone, short in (("CS+", "shock"), ("CS-", "safe")):
            columns = np.flatnonzero(here & (header.iloc[3] == tone))
            if len(columns) != expected:
                raise ValueError(f"{measure} {tone}: {len(columns)} columns, expected {expected}")
            values = rows[columns].apply(pd.to_numeric, errors="coerce")
            out[f"{measure}_{short}"] = values.mean(axis=1, skipna=False)
    return out.reset_index(drop=True)


def lc_tests(table):
    both = {
        m: ((table[f"{m}_shock"] + table[f"{m}_safe"]) / 2, table[f"{m}_shock"] - table[f"{m}_safe"])
        for m in ("pupil", "lc")
    }
    return with_holm(
        {
            name: partial_spearman_effect(both["pupil"][i], both["lc"][i], table["older"])
            for i, name in enumerate(("overall", "arousal"))
        }
    )


def with_holm(results):
    for result, p in zip(results.values(), holm_adjust([r["p"] for r in results.values()])):
        result["p_holm"] = float(p)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad pupil-link")
    parser.add_argument("step", choices=("extract", "test"))
    parser.add_argument("--tables", type=Path, required=True, help="per-person tables, not in git")
    parser.add_argument("--lists", type=Path, help="ds008302 folder (extract)")
    parser.add_argument("--digit-span", type=Path, help="ds003838 subject_features.csv (test)")
    parser.add_argument("--patients", type=Path, help="El Haj et al. xlsx (test)")
    parser.add_argument("--lc", type=Path, help="Lee et al. 2018_2_OSF_FinalData.xlsx (test)")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.step == "extract":
        names = training_people(pd.read_parquet(args.tables / TABLE))
        rows = Parallel(n_jobs=args.jobs)(delayed(person_row)(args.lists / n) for n in names)
        people = pd.DataFrame([r for r in rows if r])
        people.to_csv(args.tables / PEOPLE, index=False)
        enough = (people["n_lists"] >= MIN_LISTS).sum()  # counts only; no relation is printed
        print(f"{len(people)} training people, {enough} with {MIN_LISTS}+ lists of {LIST_LENGTH}")
        return
    from pupilad.patient_pilot import load

    result = {
        "plan": "docs/analysis_plan_pupil_link.md",
        "span": span_test(pd.read_csv(args.tables / PEOPLE)),
        "span_other_datasets": with_holm(
            {
                "ds003838": digit_span_test(pd.read_csv(args.digit_span)),
                "el_haj": patient_test(load(args.patients)),
            }
        ),
        "lc_activity": lc_tests(read_lc_table(args.lc)),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1) + "\n"
    (OUTPUT / "summary.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
