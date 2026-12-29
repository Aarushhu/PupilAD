"""LC Effort Index (LCEI): normative scoring of task-evoked pupil effort.

Pipeline, following the method text:
  1. Baseline-corrected response: dP(t) = P(t) - baseline (Mathot et al., 2018).
  2. Effort contrast per load: D(L) = response(hard) - response(easy), using the task's contrast
     (memorize - listen, incongruent - congruent, target - standard).
  3. Effort curve D(L) = b0 + b1*L + b2*L^2, fitted as a mixed-effects model on trials so each
     person's curve is shrunk toward the group curve (only a few load levels per person).
  4. Features per task: low-load effort, load slope, capacity point L* = -b1 / (2*b2), and
     efficiency (Paas & van Merrienboer, 1993: (z_accuracy - z_effort) / sqrt(2)).
  5. Normative z = (x - mu) / sigma against a healthy reference, with mu and sigma optionally
     depending on covariates such as age (Marquand et al., 2016).
  6. LCEI = z' S^-1 z (Mahalanobis distance, S = covariance of the reference z-scores), so
     features that come from the same effort curve are not double-counted. Its percentile uses
     the Hotelling T^2 distribution for a new person scored against n reference people, which is
     exact under multivariate normality and accounts for the small reference sample. The plain sum
     of squared z-scores is also reported, and the signed z-scores are kept so the direction of
     each deviation (extra effort vs. reduced response) stays visible.

Average effort (mean hard-minus-easy response, mm) is reported next to the index with its own
z-score. It isn't part of the index. It has a direction, so it is the measure for any tau
analysis (results/redesign_log.md, 28 Dec 2026); the LCEI stays the screening score.
"""

import argparse
import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
from statsmodels.regression.mixed_linear_model import MixedLM

from pupilad.paths import DS003838_DERIVED, RESULTS_DIR

TASK_CONTRASTS = {
    "digit_span": ("memorize", "listen"),
    "stroop": ("incongruent", "congruent"),
    "oddball": ("target", "standard"),
}
FEATURES = ("low_load_effort", "load_slope", "capacity_point", "efficiency")
TRIAL_COLUMNS = ("subject", "task", "condition", "load", "response")
MAX_CURVE_TERMS = 3
OPTIMIZERS = ("lbfgs", "powell")
MIN_EIGENVALUE_FRACTION = 1e-6
# Signed measures reported next to the index. Load slope is the tau measure since 29 Dec 2026
# (Festa et al., 2026: flatter slope with higher p-tau217); average effort is kept for comparison.
TAU_MEASURE = "load_slope"
AVERAGE_MEASURE = "mean_effort"
LCEI_RESULTS = RESULTS_DIR / "lcei"
EXPECTED_FALSE_ALARM_RATE = 0.05
MIN_COVARIANCE_EIGENVALUE = 1e-8
TILT_STEP_MM = 1e-4  # small, so the direction is a derivative


def baseline_corrected_response(times, diameters, baseline_window, response_window):
    """Mean of dP(t) = P(t) - baseline over the response window."""
    times = np.asarray(times, dtype=float)
    diameters = np.asarray(diameters, dtype=float)
    in_baseline = (times >= baseline_window[0]) & (times < baseline_window[1])
    in_response = (times >= response_window[0]) & (times <= response_window[1])
    if not in_baseline.any() or not in_response.any():
        return np.nan
    baseline = np.nanmean(diameters[in_baseline])
    return float(np.nanmean(diameters[in_response] - baseline))


def validate_trials(trials, contrasts=TASK_CONTRASTS):
    missing = [column for column in TRIAL_COLUMNS if column not in trials.columns]
    if missing:
        raise ValueError(f"trial table is missing columns: {missing}")
    unknown = sorted(set(trials["task"]) - set(contrasts))
    if unknown:
        raise ValueError(
            f"no effort contrast defined for tasks {unknown}; known: {list(contrasts)}"
        )
    trials = trials.copy()
    trials["subject"] = trials["subject"].astype(str)
    trials["load"] = pd.to_numeric(trials["load"], errors="coerce").fillna(0.0)
    trials["response"] = pd.to_numeric(trials["response"], errors="coerce")
    if "correct" not in trials.columns:
        trials["correct"] = np.nan
    trials["correct"] = pd.to_numeric(trials["correct"], errors="coerce")
    return trials


def effort_trials(trials, contrasts=TASK_CONTRASTS):
    """One row per hard trial with effort = response - mean easy response (same subject and load)."""
    tables = []
    for task, (hard, easy) in contrasts.items():
        task_trials = trials[trials["task"] == task]
        if task_trials.empty:
            continue
        easy_means = (
            task_trials[task_trials["condition"] == easy]
            .groupby(["subject", "load"])["response"]
            .mean()
            .rename("easy_mean")
            .reset_index()
        )
        hard_trials = task_trials[task_trials["condition"] == hard].merge(
            easy_means, on=["subject", "load"], how="inner"
        )
        hard_trials = hard_trials.dropna(subset=["response", "easy_mean"])
        hard_trials["effort"] = hard_trials["response"] - hard_trials["easy_mean"]
        tables.append(hard_trials[["subject", "task", "load", "effort", "correct"]])
    if not tables:
        raise ValueError("no hard trials with a matching easy condition were found")
    return pd.concat(tables, ignore_index=True)


@dataclass
class EffortCurve:
    """Mixed-effects fit of D(L) on standardized load x = (L - center) / scale."""

    task: str
    loads: list
    load_center: float
    load_scale: float
    fixed: list
    random_cov: list
    residual_var: float
    n_random: int

    def design(self, loads):
        x = (np.asarray(loads, dtype=float) - self.load_center) / self.load_scale
        return np.column_stack([x**power for power in range(len(self.fixed))])

    def subject_coefficients(self, loads, effort):
        """Best linear unbiased prediction of one person's curve coefficients."""
        design = self.design(loads)
        random_design = design[:, : self.n_random]
        fixed = np.asarray(self.fixed, dtype=float)
        random_cov = np.asarray(self.random_cov, dtype=float)
        residual = np.asarray(effort, dtype=float) - design @ fixed
        marginal_cov = random_design @ random_cov @ random_design.T + self.residual_var * np.eye(
            len(residual)
        )
        random_effect = random_cov @ random_design.T @ np.linalg.solve(marginal_cov, residual)
        coefficients = fixed.copy()
        coefficients[: self.n_random] += random_effect
        return coefficients


def fit_mixed_model(model):
    """First converged fit, else the last one that ran, or None if every optimizer failed.

    Statsmodels stops at the first optimizer that raises, so each one is tried separately. L-BFGS
    can step onto a singular matrix on some machines where Powell still converges.
    """
    result = None
    for method in OPTIMIZERS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = model.fit(reml=True, method=[method])
            except np.linalg.LinAlgError:
                continue
        if result.converged:
            break
    return result


def fit_effort_curve(task_effort, task):
    loads = sorted(task_effort["load"].unique())
    n_terms = min(MAX_CURVE_TERMS, len(loads))
    center = float(np.mean(loads))
    scale = float((max(loads) - min(loads)) / 2) or 1.0
    curve = EffortCurve(
        task, [float(load) for load in loads], center, scale, [0.0] * n_terms, [], 0.0, 0
    )
    design = curve.design(task_effort["load"])
    groups = task_effort["subject"].to_numpy()
    effort = task_effort["effort"].to_numpy()
    result = None
    for n_random in range(n_terms, 0, -1):
        candidate = fit_mixed_model(
            MixedLM(effort, design, groups=groups, exog_re=design[:, :n_random])
        )
        if candidate is None:
            continue
        result = candidate
        random_cov = np.atleast_2d(np.asarray(result.cov_re, dtype=float))
        smallest = np.linalg.eigvalsh(random_cov).min()
        if result.converged and smallest > MIN_EIGENVALUE_FRACTION * result.scale:
            break
    if result is None:
        raise ValueError(f"the effort curve for {task} could not be fitted")
    curve.fixed = [float(value) for value in np.asarray(result.fe_params)]
    curve.random_cov = random_cov.tolist()
    curve.residual_var = float(result.scale)
    curve.n_random = len(random_cov)
    return curve


def curve_features(curve, coefficients):
    """Low-load effort, load slope and capacity point from one person's curve coefficients."""
    coefficients = list(coefficients) + [0.0] * (MAX_CURVE_TERMS - len(coefficients))
    intercept, linear, quadratic = coefficients
    n_terms = len(curve.fixed)
    lowest, highest = curve.loads[0], curve.loads[-1]

    def to_x(load):
        return (load - curve.load_center) / curve.load_scale

    def effort_at(load):
        x = to_x(load)
        return intercept + linear * x + quadratic * x**2

    def slope_at(load):
        return (linear + 2 * quadratic * to_x(load)) / curve.load_scale

    features = {
        "low_load_effort": effort_at(lowest),
        "load_slope": linear / curve.load_scale if n_terms >= 2 else np.nan,
        "capacity_point": np.nan,
        "capacity_censored": False,
    }
    if n_terms == MAX_CURVE_TERMS:
        if quadratic < 0:
            peak = curve.load_center - linear * curve.load_scale / (2 * quadratic)
            capacity = float(np.clip(peak, lowest, highest))
        else:
            capacity = highest if slope_at(highest) > 0 else lowest
        features["capacity_point"] = capacity
        features["capacity_censored"] = capacity in (lowest, highest)
    return features


def subject_features(effort, curves):
    rows = []
    for (subject, task), group in effort.groupby(["subject", "task"]):
        if task not in curves:
            continue
        curve = curves[task]
        coefficients = curve.subject_coefficients(group["load"], group["effort"])
        rows.append(
            {
                "subject": subject,
                "task": task,
                **curve_features(curve, coefficients),
                "accuracy": group["correct"].mean(),
                "mean_effort": group["effort"].mean(),
            }
        )
    long = pd.DataFrame(rows)
    wide = long.pivot(index="subject", columns="task")
    wide.columns = [f"{task}_{name}" for name, task in wide.columns]
    return wide


@dataclass
class FeatureNorm:
    """Linear normative regression with predictive variance.

    Equivalent to Bayesian linear regression with a flat prior: mu(c) = [1, c] . beta and
    sigma(c)^2 = s^2 * (1 + [1, c] (X'X)^-1 [1, c]').
    """

    beta: list
    xtx_inverse: list
    residual_var: float
    n: int

    def predict(self, covariates):
        design = np.column_stack([np.ones(len(covariates)), covariates])
        mean = design @ np.asarray(self.beta)
        leverage = np.einsum("ij,jk,ik->i", design, np.asarray(self.xtx_inverse), design)
        return mean, np.sqrt(self.residual_var * (1 + leverage))

    def zscore(self, values, covariates):
        mean, sd = self.predict(covariates)
        return (np.asarray(values, dtype=float) - mean) / sd


def fit_norm(values, covariates):
    values = np.asarray(values, dtype=float)
    usable = ~np.isnan(values) & ~np.isnan(covariates).any(axis=1)
    design = np.column_stack([np.ones(usable.sum()), covariates[usable]])
    n, n_params = design.shape
    if n <= n_params + 1:
        return None, f"only {n} reference values"
    beta, *_ = np.linalg.lstsq(design, values[usable], rcond=None)
    residual = values[usable] - design @ beta
    residual_var = float(residual @ residual / (n - n_params))
    if residual_var <= 1e-12:
        return None, "no variation in the reference group"
    norm = FeatureNorm(
        beta.tolist(), np.linalg.pinv(design.T @ design).tolist(), residual_var, int(n)
    )
    return norm, None


def covariate_matrix(subjects, covariate_table, covariates):
    if not covariates:
        return np.empty((len(subjects), 0))
    if covariate_table is None:
        raise ValueError(f"covariates {list(covariates)} requested but no covariate table given")
    table = covariate_table.copy()
    table.index = table.index.astype(str)
    return table.reindex(subjects)[list(covariates)].to_numpy(dtype=float)


def add_efficiency(features, auxiliary_norms, covariates):
    """Efficiency = (z_accuracy - z_effort) / sqrt(2) (Paas & van Merrienboer, 1993)."""
    features = features.copy()
    tasks = {
        column.rsplit("_accuracy", 1)[0] for column in features if column.endswith("_accuracy")
    }
    for task in sorted(tasks):
        accuracy_norm = auxiliary_norms.get(f"{task}_accuracy")
        effort_norm = auxiliary_norms.get(f"{task}_mean_effort")
        if accuracy_norm is None or effort_norm is None:
            features[f"{task}_efficiency"] = np.nan
            continue
        z_accuracy = accuracy_norm.zscore(features[f"{task}_accuracy"], covariates)
        z_effort = effort_norm.zscore(features[f"{task}_mean_effort"], covariates)
        features[f"{task}_efficiency"] = (z_accuracy - z_effort) / np.sqrt(2)
    return features


@dataclass
class NormativeReference:
    curves: dict
    covariates: list
    auxiliary_norms: dict
    norms: dict
    features: list
    covariance: list
    n_reference: int
    n_covariance: int
    covariance_estimator: str
    age_range: list = None
    dropped_features: dict = field(default_factory=dict)

    def to_json(self, path):
        payload = asdict(self)
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_text())
        payload["curves"] = {
            task: EffortCurve(**curve) for task, curve in payload["curves"].items()
        }
        for key in ("auxiliary_norms", "norms"):
            payload[key] = {name: FeatureNorm(**norm) for name, norm in payload[key].items()}
        return cls(**payload)


def raw_features(trials, curves, contrasts=TASK_CONTRASTS):
    return subject_features(effort_trials(validate_trials(trials, contrasts), contrasts), curves)


def zscore_table(features, norms, covariates):
    return pd.DataFrame(
        {
            name: (
                norm.zscore(features[name], covariates)
                if name in features
                else np.full(len(features), np.nan)
            )
            for name, norm in norms.items()
        },
        index=features.index,
    )


def fit_reference(trials, covariate_table=None, covariates=(), contrasts=TASK_CONTRASTS):
    """Fit effort curves and normative models on a healthy reference group."""
    effort = effort_trials(validate_trials(trials, contrasts), contrasts)
    curves = {task: fit_effort_curve(group, task) for task, group in effort.groupby("task")}
    features = subject_features(effort, curves)
    covariate_values = covariate_matrix(features.index, covariate_table, covariates)
    dropped = {}

    auxiliary_norms = {}
    for column in features:
        if column.endswith("_accuracy") or column.endswith("_mean_effort"):
            norm, reason = fit_norm(features[column], covariate_values)
            if norm is not None:
                auxiliary_norms[column] = norm
    features = add_efficiency(features, auxiliary_norms, covariate_values)

    norms = {}
    for task in curves:
        for feature in FEATURES:
            name = f"{task}_{feature}"
            norm, reason = fit_norm(features[name], covariate_values)
            if norm is None:
                dropped[name] = reason
            else:
                norms[name] = norm

    z_reference = zscore_table(features, norms, covariate_values).dropna()
    covariance, estimator = reference_covariance(z_reference.to_numpy())
    age_range = None
    if covariate_table is not None and "age" in covariate_table:
        ages = covariate_table["age"].reindex(features.index).dropna()
        if len(ages):
            age_range = [float(ages.min()), float(ages.max())]
    return NormativeReference(
        curves=curves,
        covariates=list(covariates),
        auxiliary_norms=auxiliary_norms,
        norms=norms,
        features=list(norms),
        covariance=covariance.tolist(),
        n_reference=len(features),
        n_covariance=len(z_reference),
        covariance_estimator=estimator,
        age_range=age_range,
        dropped_features=dropped,
    )


def reference_covariance(z_reference):
    """Sample covariance of reference z-scores; Ledoit-Wolf shrinkage only if it is singular."""
    covariance = np.atleast_2d(np.cov(z_reference, rowvar=False))
    if np.linalg.eigvalsh(covariance).min() > MIN_COVARIANCE_EIGENVALUE:
        return covariance, "sample"
    return LedoitWolf().fit(z_reference).covariance_, "ledoit_wolf"


def reference_percentile(distance, n_features, n_reference):
    """Share of healthy people expected to score below `distance` (Hotelling T^2 prediction).

    For a new person, d^2 * n/(n+1) * (n-k) / (k(n-1)) follows F(k, n-k) under normality.
    """
    distance = np.asarray(distance, dtype=float)
    k = np.asarray(n_features, dtype=float)
    n = float(n_reference)
    valid = (k > 0) & (n - k > 0)
    k_safe = np.where(valid, k, 1.0)
    f_value = distance * n / (n + 1) * (n - k_safe) / (k_safe * (n - 1))
    return np.where(valid, stats.f.cdf(f_value, k_safe, np.maximum(n - k_safe, 1.0)), np.nan)


def expected_mean_distance(n_features, n_reference):
    k, n = float(n_features), float(n_reference)
    return (n + 1) / n * (n - 1) * k / (n - k - 2)


def mahalanobis(z, covariance):
    """z' S^-1 z over each row's available features, and how many features were used."""
    distances = np.full(len(z), np.nan)
    counts = np.zeros(len(z), dtype=int)
    for row_index, row in enumerate(np.asarray(z, dtype=float)):
        available = ~np.isnan(row)
        counts[row_index] = available.sum()
        if counts[row_index]:
            sub_covariance = covariance[np.ix_(available, available)]
            distances[row_index] = row[available] @ np.linalg.solve(sub_covariance, row[available])
    return distances, counts


def tilt_direction(reference):
    """Change in each feature's z when the healthy effort curve is tilted flatter.

    A tilt is more effort at the lowest load and less at the highest, with no change on average, so
    average effort and efficiency don't move. Published work agrees on this flatter rise in amnestic
    and multi-domain MCI (Granholm et al., 2017) and with higher plasma p-tau217 (Festa et al., 2026),
    but not on the overall size (docs/analysis_plan_directed_index.md). Tasks with one load have no
    rise and don't contribute.
    """
    direction = pd.Series(0.0, index=reference.features)
    for task, curve in reference.curves.items():
        if len(curve.fixed) < 2:
            continue
        tilted = np.array(curve.fixed, dtype=float)
        tilted[1] -= TILT_STEP_MM
        before, after = curve_features(curve, curve.fixed), curve_features(curve, tilted)
        for feature in ("low_load_effort", "load_slope", "capacity_point"):
            name = f"{task}_{feature}"
            if name in reference.norms:
                sd = np.sqrt(reference.norms[name].residual_var)
                direction[name] = (after[feature] - before[feature]) / (TILT_STEP_MM * sd)
    return direction


def directed_index(z, reference):
    """t' S^-1 z / sqrt(t' S^-1 t): the LCEI's features and covariance, along `tilt_direction`.

    Mean 0 and SD 1 in the healthy reference; positive = flatter rise with load than healthy.
    """
    direction = tilt_direction(reference).to_numpy()
    covariance = np.asarray(reference.covariance)
    out = np.full(len(z), np.nan)
    for i, row in enumerate(z[reference.features].to_numpy(dtype=float)):
        available = ~np.isnan(row)
        t = direction[available]
        if not t.any():
            continue
        weights = np.linalg.solve(covariance[np.ix_(available, available)], t)
        out[i] = weights @ row[available] / np.sqrt(weights @ t)
    return out


def score(trials, reference, covariate_table=None, contrasts=TASK_CONTRASTS):
    """LCEI for each subject in `trials`, measured against `reference`."""
    features = raw_features(trials, reference.curves, contrasts)
    expected = [
        f"{task}_{name}" for task in reference.curves for name in ("accuracy", "mean_effort")
    ]
    features = features.reindex(
        columns=list(dict.fromkeys([*features, *expected, *reference.features]))
    )
    covariate_values = covariate_matrix(features.index, covariate_table, reference.covariates)
    features = add_efficiency(features, reference.auxiliary_norms, covariate_values)
    z = zscore_table(features, reference.norms, covariate_values)[reference.features]
    distance, n_features = mahalanobis(z.to_numpy(), np.asarray(reference.covariance))

    result = pd.DataFrame(index=features.index)
    for name in reference.features:
        result[name] = features[name]
        result[f"z_{name}"] = z[name]
    for task in reference.curves:
        if f"{task}_capacity_censored" in features:
            result[f"{task}_capacity_censored"] = features[f"{task}_capacity_censored"].eq(True)
    result["lcei"] = distance
    result["lcei_directed"] = directed_index(z, reference)
    result["lcei_sum_sq"] = (z**2).sum(axis=1, min_count=1)
    result["n_features"] = n_features
    result["reference_percentile"] = reference_percentile(
        distance, n_features, reference.n_covariance
    )
    for task in reference.curves:
        name = f"{task}_{AVERAGE_MEASURE}"
        norm = reference.auxiliary_norms.get(name)
        result[name] = features[name]
        result[f"z_{name}"] = (
            np.nan if norm is None else norm.zscore(features[name], covariate_values)
        )
    if reference.age_range is not None:
        if covariate_table is not None and "age" in covariate_table:
            ages = covariate_table["age"].copy()
            ages.index = ages.index.astype(str)
            ages = ages.reindex(features.index)
            low, high = reference.age_range
            result["outside_reference_age"] = ((ages < low) | (ages > high)).to_numpy()
        else:
            result["outside_reference_age"] = np.nan
    return result


def leave_one_out(trials, covariate_table=None, covariates=(), contrasts=TASK_CONTRASTS):
    """Score each reference subject against a reference fitted without them."""
    trials = validate_trials(trials, contrasts)
    rows = []
    for subject in sorted(trials["subject"].unique()):
        reference = fit_reference(
            trials[trials["subject"] != subject], covariate_table, covariates, contrasts
        )
        rows.append(
            score(trials[trials["subject"] == subject], reference, covariate_table, contrasts)
        )
    return pd.concat(rows)


def calibration_summary(scores, n_reference):
    """How closely held-out healthy scores follow the expected reference distribution."""
    percentiles = scores["reference_percentile"].dropna()
    k = scores["n_features"].median()
    return {
        "n_subjects": int(len(percentiles)),
        "median_n_features": float(k),
        "mean_lcei": float(scores["lcei"].mean()),
        "expected_mean_lcei": expected_mean_distance(k, n_reference),
        "fraction_above_95th_percentile": float((percentiles > 0.95).mean()),
        "expected_fraction_above_95th_percentile": EXPECTED_FALSE_ALARM_RATE,
        "ks_uniform_p": float(stats.kstest(percentiles, "uniform").pvalue),
    }


def split_half_assignment(trials, rng=None):
    """Half (0 or 1) for each trial, alternating within each subject, task, condition and load.

    Without `rng` the split is odd/even in the order the trials appear (recording order for
    ds003838). With `rng` the order within each cell is shuffled first, giving a random split.
    Balancing within cells keeps both halves' effort curves defined at every load.
    """
    cells = ["subject", "task", "condition", "load"]
    if rng is None:
        position = trials.groupby(cells, sort=False, dropna=False).cumcount()
    else:
        shuffled = trials.assign(_order=rng.random(len(trials)))
        position = (
            shuffled.groupby(cells, sort=False, dropna=False)["_order"].rank(method="first") - 1
        )
    return (position.to_numpy() % 2).astype(int)


def half_correlations(first, second, columns):
    """Pearson r, Spearman rho and Spearman-Brown corrected r between two halves' scores."""
    joined = first[columns].join(second[columns], lsuffix="_a", rsuffix="_b", how="inner")
    out = {}
    for column in columns:
        pair = joined[[f"{column}_a", f"{column}_b"]].dropna()
        if len(pair) < 3:
            continue
        r = float(stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])[0])
        out[column] = {
            "n": int(len(pair)),
            "pearson_r": r,
            "spearman_rho": float(stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]),
            # Spearman-Brown: reliability of the full-length score from the half-length one.
            "spearman_brown": 2 * r / (1 + r),
        }
    return out


def split_half_reliability(
    trials, reference, covariate_table=None, n_random=200, seed=0, contrasts=TASK_CONTRASTS
):
    """Split-half reliability of the LCEI and each z-scored feature (ELN rubric row 3).

    Both halves are scored against the same reference, then correlated across people. Returns
    the odd/even split, a summary over `n_random` random splits, and the odd/even half scores.
    """
    trials = validate_trials(trials, contrasts).reset_index(drop=True)
    columns = ["lcei", "lcei_directed", "lcei_sum_sq", *[f"z_{name}" for name in reference.features]]
    columns += [f"z_{task}_{AVERAGE_MEASURE}" for task in reference.curves]

    def scored_halves(halves):
        return [
            score(trials[halves == half], reference, covariate_table, contrasts) for half in (0, 1)
        ]

    first, second = scored_halves(split_half_assignment(trials))
    odd_even = half_correlations(first, second, columns)

    rng = np.random.default_rng(seed)
    random_runs = [
        half_correlations(*scored_halves(split_half_assignment(trials, rng)), columns)
        for _ in range(n_random)
    ]
    random_summary = {}
    for column in columns:
        values = np.array([run[column]["spearman_brown"] for run in random_runs if column in run])
        raw = np.array([run[column]["pearson_r"] for run in random_runs if column in run])
        if len(values):
            random_summary[column] = {
                "n_splits": int(len(values)),
                "median_pearson_r": float(np.median(raw)),
                "median_spearman_brown": float(np.median(values)),
                "spearman_brown_2_5_percentile": float(np.percentile(values, 2.5)),
                "spearman_brown_97_5_percentile": float(np.percentile(values, 97.5)),
            }
    halves = first[columns].join(second[columns], lsuffix="_odd", rsuffix="_even", how="outer")
    return {"odd_even": odd_even, "random_splits": random_summary, "seed": seed}, halves


def ds003838_trials():
    """Digit span trials from ds003838: memorize vs. listen at loads 5, 9 and 13 digits."""
    return ds003838_trial_table(pd.read_csv(DS003838_DERIVED / "kept_trials.csv"))


def ds003838_trial_table(kept):
    """LCEI trial table from kept ds003838 trials (columns subject, trial, condition, load,
    d_end, n_recalled)."""
    kept = kept.sort_values(["subject", "trial"])
    is_memory = kept["condition"] == "memory"
    return pd.DataFrame(
        {
            "subject": kept["subject"],
            "trial": kept["trial"],
            "task": "digit_span",
            "condition": np.where(is_memory, "memorize", "listen"),
            "load": kept["load"],
            "response": kept["d_end"],
            "correct": np.where(is_memory, kept["n_recalled"] / kept["load"], np.nan),
        }
    )


def ds003838_covariates():
    features = pd.read_csv(DS003838_DERIVED / "subject_features.csv", index_col="subject")
    return features[["age"]]


def build_ds003838_reference(covariates, run_loo, output_dir):
    trials = ds003838_trials()
    covariate_table = ds003838_covariates()
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = fit_reference(trials, covariate_table, covariates)
    reference.to_json(output_dir / "reference_ds003838.json")
    in_sample = score(trials, reference, covariate_table)
    in_sample.to_csv(output_dir / "reference_in_sample_scores.csv")
    summary = {
        "reference": "ds003838 digit span (memorize - listen), healthy adults",
        "n_reference": reference.n_reference,
        "age_range": reference.age_range,
        "covariates": reference.covariates,
        "features": reference.features,
        "dropped_features": reference.dropped_features,
        "covariance_estimator": reference.covariance_estimator,
        "random_effects_per_task": {task: c.n_random for task, c in reference.curves.items()},
        "group_curve_fixed_effects_standardized_load": {
            task: c.fixed for task, c in reference.curves.items()
        },
        "capacity_censored_fraction": float(in_sample["digit_span_capacity_censored"].mean()),
        "feature_correlation": np.round(
            in_sample[[f"z_{name}" for name in reference.features]].corr().to_numpy(), 3
        ).tolist(),
    }
    reliability, halves = split_half_reliability(trials, reference, covariate_table)
    halves.to_csv(output_dir / "split_half_scores.csv")
    summary["split_half_reliability"] = reliability
    if run_loo:
        held_out = leave_one_out(trials, covariate_table, covariates)
        held_out.to_csv(output_dir / "leave_one_out_scores.csv")
        summary["leave_one_out_calibration"] = calibration_summary(
            held_out, reference.n_covariance - 1
        )
    (output_dir / "stats.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad lcei")
    parser.add_argument(
        "--trials",
        type=Path,
        help="CSV of trials to score (subject, task, condition, load, response[, correct]). "
        "Without it, the ds003838 reference is built and checked.",
    )
    parser.add_argument("--reference", type=Path, default=LCEI_RESULTS / "reference_ds003838.json")
    parser.add_argument(
        "--covariates-csv", type=Path, help="CSV with a subject column and covariates"
    )
    parser.add_argument("--covariates", nargs="*", default=[], help="e.g. --covariates age")
    parser.add_argument("--skip-loo", action="store_true", help="skip leave-one-out calibration")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.trials is None:
        summary = build_ds003838_reference(args.covariates, not args.skip_loo, LCEI_RESULTS)
        print(json.dumps(summary, indent=2))
        print(f"Wrote reference and scores to {LCEI_RESULTS}")
        return

    reference = NormativeReference.from_json(args.reference)
    covariate_table = (
        pd.read_csv(args.covariates_csv, index_col="subject") if args.covariates_csv else None
    )
    scores = score(pd.read_csv(args.trials), reference, covariate_table)
    output = args.output or args.trials.with_name(f"{args.trials.stem}_lcei.csv")
    scores.to_csv(output)
    if "outside_reference_age" in scores and scores["outside_reference_age"].fillna(False).any():
        print(
            "WARNING: some subjects are outside the reference age range; z-scores are extrapolated."
        )
    print(scores[["lcei", "n_features", "reference_percentile"]].to_string())
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
