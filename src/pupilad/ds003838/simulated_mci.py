"""Rubric row 6: detect simulated MCI in real ds003838 recordings.

No one in ds003838 has MCI. This module takes the real, cleaned recordings of the 41 people who
passed quality control, picks about half of them at random as "simulated patients", and adds the
change that MCI studies report to their memorize trials. Everything after that is the unchanged
pipeline: per-trial digit-window means and pupil features are recomputed from the changed traces,
the LC Effort Index is fitted without the labels, and the shared evaluation code scores it
against the answer key. The draw of patients is repeated many times, so no single lucky split
decides the answer. Each person is a patient or healthy within a repeat, never both.

This is "semi-synthetic" data: real recordings with a simulated disease change. It is not
patient data, and results support a screening signal, not a diagnosis.

Published change (Granholm et al., 2017, J Alzheimers Dis 56(4):1419-1428, Table 3; 918 men aged
56-66; change from baseline at the last digit, digit span of 3, 6 and 9 digits):
- amnestic single-domain MCI vs cognitively normal: more dilation at 3 digits (d = 0.464) and
  6 digits (d = 0.302), none at 9 digits (d = 0.093): extra effort at easy loads.
- multi-domain MCI vs cognitively normal: no difference at 3 digits (d = 0.070), less dilation
  at 6 digits (d = -0.464) and 9 digits (d = -0.341): effort that stops scaling with load.

Assumptions (stated, not from the paper):
- Loads are matched by difficulty relative to capacity, not by digit count: Granholm's 3 / 6 / 9
  (low / near capacity / overload) map to ds003838's 5 / 9 / 13, where recall is 92% / 46% / 28%.
- Cohen's d is converted to mm with the between-person SD of the memorize-minus-listen effect in
  ds003838 at that load (0.226 / 0.245 / 0.260 mm), because the device and population differ.
- Only memorize trials change. The change has the shape the synthetic generator uses: a linear
  rise across the digits to its full size at the last digit, then a return toward baseline
  (time constant 1.5 s).

v2 changes (26 Dec 2026, see results/redesign_log.md), run on the same patient draws as v1 so
each comparison is paired:
- change 2, targeted feature: score only the feature the literature predicts. Amnestic MCI is
  extra effort at low load (low-load effort); multi-domain MCI is effort that stops scaling with
  load (load slope).
- change 3, pupil plus behaviour: patients also recall fewer digits, using Granholm et al.
  (2017) Table 1 maximum forward digit span (normal 7.0 (1.3), amnestic MCI 6.8 (1.0), d = 0.16;
  multi-domain MCI 6.1 (1.4), d = 0.69). d is converted with the between-person SD of the share
  of digits recalled in ds003838 (0.088). Each recalled digit of a patient is kept with the
  probability that lowers that person's recall share by this amount. The model gets the four
  index features plus recall accuracy. Caveat: Granholm et al. used digit span among the tests
  that define MCI, so this behavioural gap is partly built into their groups.
- change 4, Isolation Forest: instead of learning patient vs healthy, learn what healthy people
  look like (training-fold healthy people only) and flag anyone unusual, as a normative
  screening tool would.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pupilad.ds003838.features import mark_inclusion
from pupilad.ds003838.loaders import load_ds003838_quality, load_ds003838_trials, load_ds003838_traces
from pupilad.ds003838.preprocess import digit_window_means
from pupilad.ds003838.pupil_features import TRACE_TIMES, digit_span_trial_features
from pupilad.evaluation import evaluate, paired_auc_difference
from pupilad.index.lcei import ds003838_trial_table, fit_reference, score
from pupilad.model.nonlinear import NormativeIsolationForest
from pupilad.paths import RESULTS_DIR
from pupilad.synthetic.digit_span import EFFECT_COV_MM2, LOADS, evoked_course
from pupilad.synthetic.score import INDEX_FEATURES

# Cohen's d by ds003838 load, from Granholm et al. (2017) Table 3 (sign: patient minus normal).
PROFILES_D = {
    "amnestic_mci": {5: 0.464, 9: 0.302, 13: 0.093},
    "multi_domain_mci": {5: 0.070, 9: -0.464, 13: -0.341},
}
EFFECT_SD_MM = {load: float(np.sqrt(EFFECT_COV_MM2[i][i])) for i, load in enumerate(LOADS)}
# Cohen's d of maximum forward digit span, normal vs patient (Granholm et al., 2017, Table 1).
BEHAVIOUR_D = {"amnestic_mci": 0.16, "multi_domain_mci": 0.69}
RECALL_SHARE_SD = 0.0879  # ds003838: between-person SD of the share of digits recalled (41 people)
TARGETED_FEATURE = {
    "amnestic_mci": "digit_span_low_load_effort",
    "multi_domain_mci": "digit_span_load_slope",
}
ACCURACY = "recall_accuracy"
N_REPEATS = 50
SCALES = (0.0, 1.0, 2.0, 3.0, 4.0)  # multiples of the published amnestic-MCI change
N_SCALE_REPEATS = 20
ROW6_TARGET_AUC = 0.85  # ELN rubric row 6
ROW7_TARGET_GAIN = 0.05  # ELN rubric row 7
RESULTS = RESULTS_DIR / "simulated_mci"


def profile_mm(profile, scale=1.0):
    return {load: scale * PROFILES_D[profile][load] * EFFECT_SD_MM[load] for load in LOADS}


def plant_subject(trials, traces, change_by_load):
    """Change every memorize trial of one person.

    The stored digit-window means were computed on the exact sample times; the saved trace is on
    a 20 Hz grid. Recomputing them from the trace would differ slightly (up to 0.015 mm) and only
    for patients, a label leak. So each stored mean gets the window mean of the change alone
    (over the samples that were valid), and a zero change leaves the trials table unchanged.
    """
    trials, traces = trials.copy(), traces.copy()
    for row, trial in enumerate(trials.itertuples()):
        if trial.condition != "memory":
            continue
        load = int(trial.load)
        original = traces[row]
        change = evoked_course(TRACE_TIMES, 0.0, load, change_by_load[load])
        traces[row] = original + change.astype(original.dtype)
        added = digit_window_means(TRACE_TIMES, np.where(np.isfinite(original), change, np.nan), load)
        for column, value in added.items():
            if np.isfinite(value):
                trials.at[trials.index[row], column] += value
    return trials, traces


def lower_recall(trials, drop, rng):
    """Thin each memorize trial's recalled digits so the person's recall share falls by `drop`."""
    trials = trials.copy()
    memory = trials["condition"] == "memory"
    share = (trials.loc[memory, "n_recalled"] / trials.loc[memory, "load"]).mean()
    keep = float(np.clip(1 - drop / share, 0, 1)) if share > 0 else 1.0
    recalled = trials.loc[memory, "n_recalled"].fillna(0).astype(int).to_numpy()
    trials.loc[memory, "n_recalled"] = rng.binomial(recalled, keep)
    return trials


def kept_with_d_end(trials):
    kept = trials[trials["keep"]].copy()
    kept["d_end"] = [row[f"d{int(row['load'])}"] for _, row in kept.iterrows()]
    return kept


def peak_contrast(trial_features):
    """Peak dilation alone, per person: mean peak on memorize trials minus listen trials."""
    means = trial_features.groupby(["subject", "condition"])["peak_dilation_mm"].mean().unstack()
    return (means["memory"] - means["control"]).rename("peak_dilation_contrast")


def load_real_data(subjects=None):
    """Cleaned data of the people who pass quality control, or of `subjects` if given (used to
    keep the same people when comparing sampling rates, rubric row 9)."""
    if subjects is None:
        quality = mark_inclusion(load_ds003838_quality())
        subjects = quality.loc[quality["included"], "subject"].tolist()
    subjects = sorted(subjects)
    trials = load_ds003838_trials(subjects)
    traces = load_ds003838_traces(subjects)
    by_subject = {s: trials[trials["subject"] == s].reset_index(drop=True) for s in subjects}
    features = {s: digit_span_trial_features(by_subject[s], {s: traces[s]}) for s in subjects}
    return {"subjects": subjects, "trials": by_subject, "traces": traces, "features": features}


_DATA = None


def _init(data):
    global _DATA
    _DATA = data


def run_one(job):
    profile, scale, repeat, seed, with_peak = job
    data = _DATA
    subjects = data["subjects"]
    rng = np.random.default_rng(seed)
    patients = set(rng.choice(subjects, len(subjects) // 2, replace=False))
    change = profile_mm(profile, scale)
    kept, features = [], []
    for s in subjects:
        trials, traces = data["trials"][s], data["traces"][s]
        if s in patients and scale:
            trials, traces = plant_subject(trials, traces, change)
            if with_peak:
                features.append(digit_span_trial_features(trials, {s: traces}))
        elif with_peak:
            features.append(data["features"][s])
        kept.append(kept_with_d_end(trials))
    lcei_trials = ds003838_trial_table(pd.concat(kept, ignore_index=True))
    scores = score(lcei_trials, fit_reference(lcei_trials))
    y = pd.Series([int(s in patients) for s in scores.index], index=scores.index)
    table = scores[INDEX_FEATURES].assign(y=y).dropna()
    result, cv_scores = evaluate(
        table[INDEX_FEATURES], table["y"], table.index, n_bootstrap=0, n_permutations=0
    )
    row = {
        "profile": profile,
        "scale": scale,
        "repeat": repeat,
        "seed": seed,
        "n_patients": len(patients),
        "n_scored": len(table),
        "n_development": result["n_people"]["development"],
        "lcei_auc": result["cross_validation"]["auc"],
    }
    if with_peak:
        peak = peak_contrast(pd.concat(features, ignore_index=True)).reindex(table.index)
        peak_result, peak_scores = evaluate(
            peak.to_frame(), table["y"], table.index, n_bootstrap=0, n_permutations=0
        )
        dev = ~table.index.isin(result["test_people"])
        gain = paired_auc_difference(
            table["y"][dev], cv_scores, peak_scores, table.index[dev], n_bootstrap=500, seed=seed
        )
        row.update(
            peak_auc=peak_result["cross_validation"]["auc"],
            gain=gain["difference"],
            gain_p=gain["p_a_not_better"],
        )
    return row


def cv_auc(table, columns, model=None):
    result, _ = evaluate(
        table[columns], table["y"], table.index, model=model, n_bootstrap=0, n_permutations=0
    )
    return result["cross_validation"]["auc"]


def run_one_v2(job):
    """v1 and v2 models on one draw of patients (profile None = no change, the null)."""
    profile, repeat, seed = job
    data = _DATA
    subjects = data["subjects"]
    rng = np.random.default_rng(seed)
    patients = set(rng.choice(subjects, len(subjects) // 2, replace=False))
    behaviour_rng = np.random.default_rng([seed, 1])
    pupil_only, both = [], []
    for s in subjects:
        trials = data["trials"][s]
        if s in patients and profile:
            trials, _ = plant_subject(trials, data["traces"][s], profile_mm(profile))
            pupil_only.append(kept_with_d_end(trials))
            drop = BEHAVIOUR_D[profile] * RECALL_SHARE_SD
            both.append(kept_with_d_end(lower_recall(trials, drop, behaviour_rng)))
        else:
            pupil_only.append(kept_with_d_end(trials))
            both.append(pupil_only[-1])
    row = {"profile": profile or "none", "repeat": repeat, "seed": seed}
    for name, kept in (("pupil", pupil_only), ("both", both)):
        lcei_trials = ds003838_trial_table(pd.concat(kept, ignore_index=True))
        scores = score(lcei_trials, fit_reference(lcei_trials))
        accuracy = lcei_trials[lcei_trials["condition"] == "memorize"].groupby("subject")["correct"].mean()
        table = scores[INDEX_FEATURES].assign(**{ACCURACY: accuracy})
        table["y"] = [int(s in patients) for s in table.index]
        table = table.dropna(subset=INDEX_FEATURES)
        if name == "pupil":
            row["v1_lcei_auc"] = cv_auc(table, INDEX_FEATURES)
            # v2 change 4: a normative Isolation Forest (healthy training people only).
            row["isolation_forest_auc"] = cv_auc(table, INDEX_FEATURES, NormativeIsolationForest())
            for target_profile, feature in TARGETED_FEATURE.items():
                row[f"targeted_{feature}_auc"] = cv_auc(table, [feature])
        else:
            row["behaviour_only_auc"] = cv_auc(table, [ACCURACY])
            row["pupil_plus_behaviour_auc"] = cv_auc(table, [*INDEX_FEATURES, ACCURACY])
            row["isolation_forest_pupil_plus_behaviour_auc"] = cv_auc(
                table, [*INDEX_FEATURES, ACCURACY], NormativeIsolationForest()
            )
    return row


def jobs_v2(first_seed=6000, n_null=50):
    """Same seeds as the v1 literature-size repeats, so patients match; plus null draws."""
    out, seed = [], first_seed
    for profile in PROFILES_D:
        for repeat in range(N_REPEATS):
            out.append((profile, repeat, seed))
            seed += 1
    for repeat in range(n_null):
        out.append((None, repeat, 9000 + repeat))
    return out


def summarise_v2(runs):
    columns = [c for c in runs.columns if c.endswith("_auc")]
    rows = []
    for profile, g in runs.groupby("profile"):
        for column in columns:
            values = g[column]
            rows.append(
                {
                    "profile": profile,
                    "model": column.removesuffix("_auc"),
                    "repeats": len(values),
                    "auc_median": values.median(),
                    "auc_2_5": values.quantile(0.025),
                    "auc_97_5": values.quantile(0.975),
                    "share_reaching_target": (values >= ROW6_TARGET_AUC).mean(),
                }
            )
    return pd.DataFrame(rows)


def jobs(first_seed=6000):
    out, seed = [], first_seed
    for profile in PROFILES_D:
        for repeat in range(N_REPEATS):
            out.append((profile, 1.0, repeat, seed, True))
            seed += 1
    for scale in SCALES:
        for repeat in range(N_SCALE_REPEATS):
            out.append(("amnestic_mci", scale, repeat, seed, False))
            seed += 1
    return out


def summarise(runs):
    rows = []
    for (profile, scale), g in runs.groupby(["profile", "scale"]):
        row = {
            "profile": profile,
            "scale": scale,
            "repeats": len(g),
            "lcei_auc_median": g["lcei_auc"].median(),
            "lcei_auc_2_5": g["lcei_auc"].quantile(0.025),
            "lcei_auc_97_5": g["lcei_auc"].quantile(0.975),
            "share_reaching_target": (g["lcei_auc"] >= ROW6_TARGET_AUC).mean(),
        }
        with_peak = g[g["peak_auc"].notna()] if "peak_auc" in g else g.iloc[:0]
        if len(with_peak):
            row.update(
                repeats_with_peak=len(with_peak),
                peak_auc_median=with_peak["peak_auc"].median(),
                gain_median=with_peak["gain"].median(),
                gain_2_5=with_peak["gain"].quantile(0.025),
                gain_97_5=with_peak["gain"].quantile(0.975),
                share_gain_met=(
                    (with_peak["gain"] >= ROW7_TARGET_GAIN) & (with_peak["gain_p"] < 0.05)
                ).mean(),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad simulated-mci")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--v2", action="store_true", help="v2 changes 2 and 3 (targeted, behaviour)")
    parser.add_argument("--subjects-from", type=Path, help="quality.csv whose included people to use")
    args = parser.parse_args(argv)
    subjects = None
    if args.subjects_from:
        quality = pd.read_csv(args.subjects_from)
        subjects = quality.loc[quality["included"], "subject"].tolist()
    data = load_real_data(subjects)
    if args.v2:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(data,)) as pool:
            runs = pd.DataFrame(list(pool.map(run_one_v2, jobs_v2())))
        args.out.mkdir(parents=True, exist_ok=True)
        runs.to_csv(args.out / "v2_runs.csv", index=False, float_format="%.4f")
        summary = summarise_v2(runs)
        summary.to_csv(args.out / "v2_summary.csv", index=False, float_format="%.3f")
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        return
    job_list = jobs()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(data,)) as pool:
        runs = pd.DataFrame(list(pool.map(run_one, job_list)))
    args.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "runs.csv", index=False, float_format="%.4f")
    summary = summarise(runs)
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.3f")
    (args.out / "profiles.json").write_text(
        json.dumps(
            {
                "source": "Granholm et al. 2017, J Alzheimers Dis 56(4):1419-1428, Table 3",
                "cohens_d_by_ds003838_load": PROFILES_D,
                "between_person_sd_mm": EFFECT_SD_MM,
                "change_mm": {p: profile_mm(p) for p in PROFILES_D},
                "n_people": len(data["subjects"]),
            },
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
