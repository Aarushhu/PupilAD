"""Group summaries that the tau + pupil simulation is built from.

Tau side: ADNI (first plasma pTau217 draw, with diagnosis, MMSE and age within 90 days).
Pupil side: El Haj et al. (2022), doi:10.17179/excli2021-4568, and David et al. (2025), fcaf236.
Only means, SDs, counts and regression coefficients are written, never a person's data, and any
diagnosis with fewer than 10 people is refused.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pupilad.adni.loaders import (
    build_matched_table,
    load_fujirebio_ptau217,
    load_score_visits,
    nearest_visit,
)
from pupilad.patient_pilot import load as load_patients
from pupilad.patient_pilot import mmse_slope
from pupilad.paths import ADNI_RAW, PATIENT_AD_FILE, TAU_PUPIL_RESULTS

DIAGNOSES = ("CN", "MCI", "Dementia")
MIN_CELL = 10  # analysis plan 4.1
SPAN_WINDOW_DAYS = 365  # analysis plan, digit span check
CONSERVATIVE_D = 0.46  # AD vs healthy, David et al. (2025)
MCI_SHARE_OF_GAP = 0.5  # assumption: MCI is halfway


def ols(y, columns):
    """Coefficients by name, and the residual SD."""
    design = np.column_stack(list(columns.values())).astype(float)
    y = np.asarray(y, dtype=float)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    sd = float(np.sqrt(residual @ residual / (len(y) - design.shape[1])))
    return {"coefficients": dict(zip(columns, map(float, beta))), "residual_sd": sd}


def diagnosis_columns(table):
    return {
        "intercept": np.ones(len(table)),
        "mci": table["diagnosis"] == "MCI",
        "dementia": table["diagnosis"] == "Dementia",
    }


def summarise(table):
    groups = {}
    for diagnosis in DIAGNOSES:
        g = table[table["diagnosis"] == diagnosis]
        if len(g) < MIN_CELL:
            raise ValueError(f"fewer than {MIN_CELL} people with {diagnosis}: not written")
        groups[diagnosis] = {
            "n": len(g),
            "share": len(g) / len(table),
            **{
                name: [float(g[name].mean()), float(g[name].std(ddof=1))]
                for name in ("log_ptau217", "mmse", "age")
            },
        }
    return groups


def tau_side(table):
    """Summaries of a person table with diagnosis, mmse, age, log_ptau217 and (some) span."""
    table = table[table["diagnosis"].isin(DIAGNOSES)]
    table = table.dropna(subset=["log_ptau217", "mmse", "age"])
    with_span = table.dropna(subset=["span"])

    def covariates(t):
        return {**diagnosis_columns(t), "mmse": t["mmse"], "age": t["age"]}

    return {
        "source": "ADNI, first Fujirebio plasma pTau217 draw; diagnosis, MMSE and age within 90 days",
        "note": "group summaries only; log is the natural log; [mean, SD]",
        "n_people": len(table),
        "groups": summarise(table),
        "log_ptau217_on_diagnosis_mmse_age": ols(table["log_ptau217"], covariates(table)),
        "digit_span_subset": {
            "n_people": len(with_span),
            "groups": {k: {"n": v["n"]} for k, v in summarise(with_span).items()},
            "log_ptau217_with_span": ols(
                with_span["log_ptau217"], {**covariates(with_span), "span": with_span["span"]}
            ),
            "span_on_diagnosis_mmse_age": ols(with_span["span"], covariates(with_span)),
        },
    }


def adni_table(adni_dir=ADNI_RAW):
    adni_dir = Path(adni_dir)
    anchors = load_fujirebio_ptau217(adni_dir)
    table = build_matched_table(anchors, adni_dir).rename(columns={"MMSE": "mmse"})
    table["log_ptau217"] = np.log(table["ptau217"])
    spans = load_score_visits("NEUROBAT.csv", "DSPANBLTH", adni_dir)
    table["span"] = nearest_visit(anchors, spans, SPAN_WINDOW_DAYS)
    return table[["diagnosis", "mmse", "age", "log_ptau217", "span"]]


def pupil_side(patients):
    """Pupil settings from the step 2 table (`patient_pilot.load`)."""
    healthy = patients[patients["ad"] == 0]
    ad = patients[patients["ad"] == 1]
    sd = float(healthy["rise_backward"].std(ddof=1))
    slope = mmse_slope(patients)
    with_span = ols(
        patients["rise_backward"],
        {
            "intercept": np.ones(len(patients)),
            "ad": patients["ad"],
            "mmse": patients["mmse"],
            "span": patients["span_backward"],
        },
    )
    return {
        "source": "El Haj et al. (2022), pupil rise from counting to backward span (mm)",
        "healthy_mean_mm": float(healthy["rise_backward"].mean()),
        "within_group_sd_mm": sd,
        "healthy_mmse_sd": float(healthy["mmse"].std(ddof=1)),
        "ad_gap_mm": {
            "conservative": -CONSERVATIVE_D * sd,  # David et al. (2025)
            "large": float(ad["rise_backward"].mean() - healthy["rise_backward"].mean()),
        },
        "mci_share_of_gap": MCI_SHARE_OF_GAP,
        "mmse_slope_mm_per_point": slope["mm_per_mmse_point"],
        "mmse_slope_ci95": slope["ci95"],
        "rise_with_span": with_span,
        "warnings": [
            "The large gap comes from groups tested in different places (clinic, university).",
            "MCI halfway is an assumption.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad tau-pupil-inputs")
    parser.add_argument("--adni", type=Path, default=ADNI_RAW)
    parser.add_argument("--patients", type=Path, default=PATIENT_AD_FILE)
    parser.add_argument("--out", type=Path, default=TAU_PUPIL_RESULTS)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, result in (
        ("tau_side.json", tau_side(adni_table(args.adni))),
        ("pupil_side.json", pupil_side(load_patients(args.patients))),
    ):
        (args.out / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


def load_inputs(folder=TAU_PUPIL_RESULTS):
    return tuple(
        json.loads((Path(folder) / name).read_text(encoding="utf-8"))
        for name in ("tau_side.json", "pupil_side.json")
    )


if __name__ == "__main__":
    main()
