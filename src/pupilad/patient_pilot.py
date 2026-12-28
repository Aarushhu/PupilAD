"""Pilot on real patients: does the pupil's effort response separate mild Alzheimer's from healthy?

Step 2 of `docs/analysis_plan_tau_pupil.md`, which fixes every measure, direction and pass/fail
rule below before scoring. Data: El Haj et al. (2022), EXCLI Journal 21:307-316, one row per person
(24 mild AD, 24 healthy): MMSE, spans and mean pupil size (mm) while counting and during forward
and backward digit span. There are no raw traces, so the LC Effort Index can't be computed.

Only group summaries and test results are written. A screening signal, not a diagnosis.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from pupilad.evaluation import N_BOOTSTRAP, SEED, auc_with_ci, logistic_model
from pupilad.paths import PATIENT_AD_FILE, PATIENT_AD_RESULTS

MD5 = "85c79bc978c8af1b99f736ea77c90401"  # docs/datasets.md
COLUMNS = {
    "group": "group",
    "MMSE": "mmse",
    "digit.forward": "span_forward",
    "digit.backward": "span_backward",
    "pupil.counting": "counting_mm",
    "pupil.forward": "forward_mm",
    "pupil.backward": "backward_mm",
}
GROUPS = {"Alzheimer": 1, "Control": 0}
MET_AUC, PARTLY_AUC = 0.85, 0.75  # paper Table 2, row 6
PERCENT_RISE_MAX_LOSS = 0.10  # analysis plan, setting check 2

# Every measure is scored in one direction, fixed in advance: smaller = AD.
MEASURES = {
    "rise_backward": "primary",
    "rise_forward": "secondary",
    "rise_backward_pct": "setting check",
    "counting_mm": "setting check",
    "mmse": "behaviour (circular: MMSE was part of the diagnosis)",
    "span_backward": "behaviour",
}
# Exploratory logistic models, scored by leave-one-out.
MODELS = {
    "rise_backward + counting_mm": ["rise_backward", "counting_mm"],
    "span_backward": ["span_backward"],
    "span_backward + rise_backward": ["span_backward", "rise_backward"],
}


def load(path=PATIENT_AD_FILE):
    path = Path(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{path.name} is not the file described in docs/datasets.md")
    sheets = pd.read_excel(path, sheet_name=None)
    return prepare(next(s for s in sheets.values() if set(COLUMNS) <= set(s.columns)))


def prepare(sheet):
    table = sheet[list(COLUMNS)].rename(columns=COLUMNS)
    table = table[table.drop(columns="group").notna().any(axis=1)].reset_index(drop=True)
    table["ad"] = table["group"].str.strip().map(GROUPS)
    if table.isna().any().any():
        raise ValueError("missing values or an unknown group label")
    table["ad"] = table["ad"].astype(int)
    table["rise_backward"] = table["backward_mm"] - table["counting_mm"]
    table["rise_forward"] = table["forward_mm"] - table["counting_mm"]
    table["rise_backward_pct"] = 100 * table["rise_backward"] / table["counting_mm"]
    return table


def cohens_d(patients, controls):
    """Standardized difference, patients minus controls (pooled SD; Cohen, 1988)."""
    n_a, n_b = len(patients), len(controls)
    pooled = ((n_a - 1) * np.var(patients, ddof=1) + (n_b - 1) * np.var(controls, ddof=1)) / (
        n_a + n_b - 2
    )
    return float((np.mean(patients) - np.mean(controls)) / np.sqrt(pooled))


def stratified_ci(patients, controls, statistic, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    """Percentile 95% CI, resampling people within each group."""
    rng = np.random.default_rng(seed)
    values = [
        statistic(rng.choice(patients, len(patients)), rng.choice(controls, len(controls)))
        for _ in range(n_bootstrap)
    ]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def auc_smaller_is_ad(patients, controls):
    """Share of patient-control pairs where the patient is smaller (ties count half): the AUC."""
    difference = np.subtract.outer(np.asarray(patients), np.asarray(controls))
    return float(np.mean(difference < 0) + 0.5 * np.mean(difference == 0))


def compare(table, measure, n_bootstrap=N_BOOTSTRAP):
    patients = table.loc[table["ad"] == 1, measure].to_numpy(float)
    controls = table.loc[table["ad"] == 0, measure].to_numpy(float)
    return {
        "role": MEASURES.get(measure),
        "ad_mean_sd": [float(patients.mean()), float(patients.std(ddof=1))],
        "healthy_mean_sd": [float(controls.mean()), float(controls.std(ddof=1))],
        "auc": auc_smaller_is_ad(patients, controls),
        "auc_ci95": stratified_ci(patients, controls, auc_smaller_is_ad, n_bootstrap),
        "auc_ci95_unstratified": auc_with_ci(
            table["ad"], -table[measure], n_bootstrap=n_bootstrap
        )["auc_ci95"],
        "mann_whitney_p": float(
            stats.mannwhitneyu(patients, controls, alternative="two-sided").pvalue
        ),
        "cohens_d": cohens_d(patients, controls),
        "cohens_d_ci95": stratified_ci(patients, controls, cohens_d, n_bootstrap),
    }


def verdict(auc, lower_bound):
    if auc < PARTLY_AUC or lower_bound <= 0.5:
        return "not met"
    return "met" if auc >= MET_AUC else "partly met"


def leave_one_out_auc(table, columns, n_bootstrap=N_BOOTSTRAP):
    probabilities = cross_val_predict(
        logistic_model(), table[columns], table["ad"], cv=LeaveOneOut(), method="predict_proba"
    )[:, 1]
    return auc_with_ci(table["ad"], probabilities, n_bootstrap=n_bootstrap)


def mmse_slope(table):
    """Slope of the rise on MMSE with group held fixed: an input to the step 4 simulation."""
    design = np.column_stack([np.ones(len(table)), table["ad"], table["mmse"]])
    rise = table["rise_backward"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(design, rise, rcond=None)
    residual = rise - design @ beta
    freedom = len(table) - design.shape[1]
    variance = residual @ residual / freedom
    error = float(np.sqrt(variance * np.linalg.inv(design.T @ design)[2, 2]))
    half_width = stats.t.ppf(0.975, freedom) * error
    return {
        "mm_per_mmse_point": float(beta[2]),
        "ci95": [float(beta[2] - half_width), float(beta[2] + half_width)],
        "residual_sd_mm": float(np.sqrt(variance)),
    }


def run(table, n_bootstrap=N_BOOTSTRAP):
    measures = {name: compare(table, name, n_bootstrap) for name in MEASURES}
    primary = measures["rise_backward"]
    counting, percent = measures["counting_mm"], measures["rise_backward_pct"]
    return {
        "question": "Does a smaller pupil rise from counting to backward span mark mild AD?",
        "source": "El Haj et al. (2022), doi:10.17179/excli2021-4568",
        "claim": "pilot on real patients; a screening signal, not a diagnosis",
        "n_ad": int(table["ad"].sum()),
        "n_healthy": int((table["ad"] == 0).sum()),
        "direction": "smaller = AD for every measure, fixed before scoring",
        "primary_verdict": verdict(primary["auc"], primary["auc_ci95"][0]),
        "setting_checks": {
            "counting_auc_as_high_as_primary": bool(counting["auc"] >= primary["auc"]),
            "percent_rise_auc_lower_by_more_than_0.10": bool(
                primary["auc"] - percent["auc"] > PERCENT_RISE_MAX_LOSS
            ),
        },
        "pupil_mm_by_condition": {
            name: compare(table, name, n_bootstrap)
            for name in ("counting_mm", "forward_mm", "backward_mm")
        },
        "measures": measures,
        "exploratory_leave_one_out": {
            name: leave_one_out_auc(table, columns, n_bootstrap)
            for name, columns in MODELS.items()
        },
        "rise_on_mmse_within_group": mmse_slope(table),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad patient-pilot")
    parser.add_argument("--input", type=Path, default=PATIENT_AD_FILE)
    parser.add_argument("--output", type=Path, default=PATIENT_AD_RESULTS / "pilot.json")
    args = parser.parse_args(argv)
    result = run(load(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
