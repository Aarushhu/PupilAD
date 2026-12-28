from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pupilad.index import lcei
from pupilad.index.lcei import (
    EffortCurve,
    NormativeReference,
    baseline_corrected_response,
    curve_features,
    expected_mean_distance,
    fit_mixed_model,
    fit_norm,
    fit_reference,
    mahalanobis,
    reference_percentile,
    score,
    split_half_assignment,
    split_half_reliability,
    validate_trials,
)

LOADS = (5, 9, 13)
TRIALS_PER_CELL = 8


def simulate_subject(subject, rng, low_load_shift=0.0):
    """Digit span with a concave effort curve peaking near load 9.5, plus a single-load Stroop."""
    rows = []
    capacity = rng.normal(9.5, 1.0)
    amplitude = rng.normal(0.3, 0.05)
    for load in LOADS:
        effort = amplitude - 0.004 * (load - capacity) ** 2
        effort += low_load_shift if load == LOADS[0] else 0.0
        for _ in range(TRIALS_PER_CELL):
            rows.append((subject, "digit_span", "listen", load, rng.normal(0, 0.05), np.nan))
            accuracy = np.clip(1.05 - 0.04 * load + rng.normal(0, 0.05), 0, 1)
            rows.append(
                (subject, "digit_span", "memorize", load, effort + rng.normal(0, 0.05), accuracy)
            )
    for _ in range(TRIALS_PER_CELL):
        rows.append((subject, "stroop", "congruent", np.nan, rng.normal(0, 0.05), 1.0))
        rows.append(
            (
                subject,
                "stroop",
                "incongruent",
                np.nan,
                0.1 + rng.normal(0, 0.05),
                rng.uniform(0.8, 1),
            )
        )
    return rows


def simulate(n_subjects, seed, prefix="H", **kwargs):
    rng = np.random.default_rng(seed)
    rows = [
        row
        for i in range(n_subjects)
        for row in simulate_subject(f"{prefix}{i:03d}", rng, **kwargs)
    ]
    return pd.DataFrame(
        rows, columns=["subject", "task", "condition", "load", "response", "correct"]
    )


@pytest.fixture(scope="module")
def reference():
    return fit_reference(simulate(40, seed=0))


def test_baseline_correction_subtracts_pre_stimulus_mean():
    times = np.array([-1.0, -0.5, 0.0, 1.0, 2.0])
    diameters = np.array([4.0, 4.2, 4.5, 4.6, 4.7])
    response = baseline_corrected_response(times, diameters, (-1.0, 0.0), (0.0, 2.0))
    assert response == pytest.approx(np.mean([4.5, 4.6, 4.7]) - 4.1)


def standard_curve():
    return EffortCurve("digit_span", [5.0, 9.0, 13.0], 9.0, 4.0, [0.0, 0.0, 0.0], [[0.0]], 1.0, 1)


def test_capacity_point_matches_vertex_formula():
    beta0, beta1, beta2 = 0.1, 0.12, -0.006
    curve = standard_curve()
    center, scale = curve.load_center, curve.load_scale
    a = beta0 + beta1 * center + beta2 * center**2
    b = (beta1 + 2 * beta2 * center) * scale
    c = beta2 * scale**2
    features = curve_features(curve, [a, b, c])
    assert features["capacity_point"] == pytest.approx(-beta1 / (2 * beta2))
    assert features["low_load_effort"] == pytest.approx(beta0 + beta1 * 5 + beta2 * 25)
    assert features["load_slope"] == pytest.approx(beta1 + 2 * beta2 * center)
    assert not features["capacity_censored"]


def test_capacity_is_censored_when_curve_never_levels_off():
    curve = standard_curve()
    still_rising = curve_features(curve, [0.2, 0.1, 0.02])
    assert still_rising["capacity_point"] == 13.0 and still_rising["capacity_censored"]
    falling_from_start = curve_features(curve, [0.2, -0.1, 0.01])
    assert falling_from_start["capacity_point"] == 5.0


def test_mahalanobis_reduces_to_sum_of_squares_and_skips_missing():
    z = np.array([[1.0, 2.0, np.nan], [0.0, 0.0, 3.0]])
    distance, counts = mahalanobis(z, np.eye(3))
    assert distance == pytest.approx([5.0, 9.0])
    assert list(counts) == [2, 3]


def test_norm_with_age_covariate_recovers_trend():
    rng = np.random.default_rng(3)
    ages = rng.uniform(60, 80, 200)
    values = 2.0 - 0.02 * ages + rng.normal(0, 0.1, 200)
    norm, _ = fit_norm(values, ages[:, None])
    mean, sd = norm.predict(np.array([[70.0]]))
    assert mean[0] == pytest.approx(0.6, abs=0.03)
    assert sd[0] == pytest.approx(0.1, abs=0.02)


def test_constant_feature_is_dropped():
    norm, reason = fit_norm(np.ones(20), np.empty((20, 0)))
    assert norm is None and "variation" in reason


def test_unknown_task_is_rejected():
    trials = simulate(2, seed=1).assign(task="nback")
    with pytest.raises(ValueError, match="nback"):
        validate_trials(trials)


def test_reference_curve_recovers_group_capacity(reference):
    held_out = simulate(40, seed=5, prefix="N")
    scores = score(held_out, reference)
    assert scores["digit_span_capacity_point"].median() == pytest.approx(9.5, abs=1.0)
    assert set(reference.features) >= {"digit_span_low_load_effort", "stroop_efficiency"}
    assert "stroop_capacity_point" in reference.dropped_features


def test_extra_low_load_effort_raises_lcei(reference):
    healthy = score(simulate(15, seed=7, prefix="N"), reference)
    raised = score(simulate(15, seed=8, prefix="M", low_load_shift=0.25), reference)
    assert raised["z_digit_span_low_load_effort"].median() > 2
    assert raised["lcei"].median() > healthy["lcei"].median()
    assert healthy["reference_percentile"].between(0, 1).all()


def test_missing_task_uses_fewer_features(reference):
    digit_span_only = simulate(3, seed=9, prefix="D").query("task == 'digit_span'")
    scores = score(digit_span_only, reference)
    assert (scores["n_features"] == 4).all()
    assert scores["lcei"].notna().all()


def test_reference_json_round_trip(tmp_path, reference):
    path = tmp_path / "reference.json"
    reference.to_json(path)
    held_out = simulate(4, seed=11, prefix="R")
    original = score(held_out, reference)
    reloaded = score(held_out, NormativeReference.from_json(path))
    pd.testing.assert_frame_equal(original, reloaded)


def test_percentile_matches_hotelling_simulation():
    rng = np.random.default_rng(17)
    n, k = 30, 4
    distances = []
    for _ in range(2000):
        reference_sample = rng.normal(size=(n, k))
        new = rng.normal(size=k) - reference_sample.mean(axis=0)
        distances.append(new @ np.linalg.solve(np.cov(reference_sample, rowvar=False), new))
    percentiles = reference_percentile(np.array(distances), np.full(2000, k), n)
    assert np.mean(distances) == pytest.approx(expected_mean_distance(k, n), rel=0.1)
    assert (percentiles > 0.95).mean() == pytest.approx(0.05, abs=0.015)


def test_held_out_healthy_percentiles_are_calibrated(reference):
    scores = score(simulate(80, seed=13, prefix="C"), reference)
    assert reference.covariance_estimator == "sample"
    assert stats.kstest(scores["reference_percentile"], "uniform").pvalue > 0.001
    assert (scores["reference_percentile"] > 0.95).mean() < 0.15


class FakeModel:
    """Stands in for MixedLM: each optimizer either raises or returns a result."""

    def __init__(self, outcomes):
        self.outcomes = outcomes

    def fit(self, reml, method):
        outcome = self.outcomes[method[0]]
        if outcome is None:
            raise np.linalg.LinAlgError("Singular matrix")
        return outcome


def test_second_optimizer_is_used_when_the_first_one_crashes():
    converged = SimpleNamespace(converged=True)
    assert fit_mixed_model(FakeModel({"lbfgs": None, "powell": converged})) is converged
    assert fit_mixed_model(FakeModel({"lbfgs": None, "powell": None})) is None


def test_first_optimizer_is_kept_when_it_converges():
    first, second = SimpleNamespace(converged=True), SimpleNamespace(converged=True)
    assert fit_mixed_model(FakeModel({"lbfgs": first, "powell": second})) is first


def test_split_half_alternates_within_each_cell():
    trials = simulate(3, seed=11)
    cells = ["subject", "task", "condition", "load"]
    for rng in (None, np.random.default_rng(0)):
        halves = trials.assign(half=split_half_assignment(trials, rng))
        counts = halves.groupby(cells)["half"].agg(["sum", "count"])
        assert ((counts["count"] - 2 * counts["sum"]).abs() <= 1).all()


def test_split_half_reliability_is_high_for_stable_differences(reference):
    trials = pd.concat(
        [simulate(10, seed=21, prefix="N"), simulate(10, seed=22, prefix="M", low_load_shift=0.25)]
    )
    result, halves = split_half_reliability(trials, reference, n_random=5)
    assert result["odd_even"]["lcei"]["spearman_brown"] > 0.7
    assert result["random_splits"]["lcei"]["n_splits"] == 5
    assert len(halves) == 20


def test_split_half_reliability_is_low_without_real_differences(reference):
    rng = np.random.default_rng(31)
    trials = simulate(20, seed=32, prefix="N")
    # Same expected response for everyone: any difference between people is trial noise.
    trials["response"] = rng.normal(0, 0.05, len(trials)) + np.where(
        trials["condition"] == "memorize", 0.25, 0.0
    )
    result, _ = split_half_reliability(trials, reference, n_random=5)
    assert result["random_splits"]["z_digit_span_low_load_effort"]["median_spearman_brown"] < 0.7


def test_average_effort_is_reported_with_a_direction_and_does_not_change_the_index():
    rng = np.random.default_rng(0)
    rows = []
    for person in range(40):
        effect = 0.3 + rng.normal(0, 0.2) - (1.5 if person == 39 else 0)
        for load in (5, 9, 13):
            for condition, mean in (("listen", 0.0), ("memorize", effect)):
                for value in rng.normal(mean, 0.3, 12):
                    rows.append((f"p{person:02d}", "digit_span", condition, load, value, 0.8))
    trials = pd.DataFrame(rows, columns=["subject", "task", "condition", "load", "response", "correct"])
    trials["correct"] += rng.normal(0, 0.05, len(trials))
    reference = lcei.fit_reference(trials[trials["subject"] != "p39"])
    scores = lcei.score(trials, reference)
    assert scores.loc["p39", "z_digit_span_mean_effort"] < -3
    assert "digit_span_mean_effort" not in reference.features
    assert scores["n_features"].max() == len(lcei.FEATURES)
