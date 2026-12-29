"""Tests for the LC Effort Index with a direction, on made-up people only."""

import numpy as np
import pytest

from pupilad import directed_index as di
from pupilad.index.lcei import directed_index, fit_reference, score, tilt_direction
from pupilad.synthetic.digit_span import Settings
from pupilad.synthetic.sweep import fast_cohort


@pytest.fixture(scope="module")
def healthy():
    trials, _ = fast_cohort(Settings(n_per_group=30, effect_d=0.0, seed=3))
    return trials, fit_reference(trials)


def test_direction_is_a_flatter_rise_with_the_same_average(healthy):
    t = tilt_direction(healthy[1])
    assert t["digit_span_load_slope"] < 0 < t["digit_span_low_load_effort"]
    assert t["digit_span_efficiency"] == 0


def test_directed_index_is_standardized_in_the_reference(healthy):
    trials, reference = healthy
    values = score(trials, reference)["lcei_directed"]
    assert values.mean() == pytest.approx(0, abs=1e-6)
    assert values.std(ddof=1) == pytest.approx(1, abs=0.01)


def test_it_keeps_the_sign_that_the_old_index_loses(healthy):
    trials, reference = healthy
    scores = score(trials, reference)
    z = scores[[f"z_{f}" for f in reference.features]]
    z.columns = reference.features
    np.testing.assert_allclose(directed_index(-z, reference), -directed_index(z, reference))


def test_flattened_people_score_higher():
    settings = Settings(n_per_group=30, effect_d=0.0, seed=5)
    flat = np.zeros((60, 3))
    flat[:30] = [0.3, 0.0, -0.3]
    plain, _ = fast_cohort(settings)
    changed, _ = fast_cohort(settings, extra_mm=flat)
    reference = fit_reference(plain)
    name = "lcei_directed"
    gain = score(changed, reference)[name] - score(plain, reference)[name]
    first = gain.index < "sub-S031"
    assert gain[first].mean() > 0.5
    assert gain[~first].abs().max() < 1e-9


def test_one_value_per_person_still_changes_every_load():
    settings = Settings(n_per_group=2, effect_d=0.0, seed=1)
    a, _ = fast_cohort(settings, extra_mm=np.full(4, 0.2))
    b, _ = fast_cohort(settings, extra_mm=np.full((4, 3), 0.2))
    assert a.equals(b)


def test_planted_tilt_has_the_requested_correlation():
    rng = np.random.default_rng(0)
    z = rng.standard_normal(200_000)
    natural = di.true_slope_sd() * rng.standard_normal(200_000)
    change = di.tilt_mm(z, -0.36)
    slope = natural + change[:, 2] - change[:, 0]
    assert np.corrcoef(slope, z)[0, 1] == pytest.approx(-0.36, abs=0.01)
    assert np.allclose(change.sum(axis=1), 0)


def test_published_interval():
    low, high = di.fisher_interval(-0.36, 35)
    assert (round(low, 2), round(high, 2)) == (-0.62, -0.03)


def test_trials_needed_and_specificity():
    assert di.trials_needed(0.7) == pytest.approx(1)
    assert di.trials_needed(0.5) == pytest.approx(7 / 3)
    result = di.specificity_at_sensitivity(np.arange(20.0), np.arange(10.0, 30.0))
    assert result == {"sensitivity": 0.85, "specificity": 0.65}


def test_small_runs_of_the_simulated_tests():
    normal = {"n": 50, "share": 0.5, "log_ptau217": [-2, 0.7], "mmse": [29, 1], "age": [72, 8]}
    groups = {
        "CN": normal,
        "MCI": {**normal, "share": 0.3, "log_ptau217": [-1.4, 0.8]},
        "Dementia": {**normal, "share": 0.2, "log_ptau217": [-0.6, 0.7]},
    }
    model = {
        "coefficients": {"intercept": -2, "mci": 0.6, "dementia": 1.4, "mmse": 0, "age": 0},
        "residual_sd": 0.7,
    }
    tau = {"groups": groups, "log_ptau217_on_diagnosis_mmse_age": model}
    row = di.tau_study((tau, "published", -0.36, 50, 0))
    assert set(di.MEASURES) <= {k.removesuffix("_found") for k in row}
    chain = [di.chain_study((tau, name, r, 0)) for name, r in (("published", -0.36), ("none", 0.0))]
    summary = di.summarise_chain(chain)["results"]
    assert summary["published"]["planted_d_dementia"]["median"] > 0
    assert summary["none"]["planted_d_dementia"]["median"] == 0


def test_every_planted_draw_has_the_same_draw_without_a_change():
    jobs = di.mci_jobs()
    planted = {seed for profile, _, seed in jobs if profile}
    none = [seed for profile, _, seed in jobs if profile is None]
    assert planted <= set(none)
    assert len(none) == len(set(none)) == 150
    aucs = ("v1", "directed", "load_slope", "old_index")
    rows = [
        {"profile": p or "none", "repeat": r, "seed": s, **{f"{a}_auc": 0.6 if p else 0.5 for a in aucs}}
        for p, r, s in jobs
    ]
    result = di.summarise_mci(rows)["profiles"]["amnestic_mci"]
    assert result["gain_from_change_directed_auc"]["median"] == pytest.approx(0.1)


def test_goal_map_is_drawn_from_the_committed_results(tmp_path):
    from pupilad import goal_map
    from pupilad.paths import RESULTS_DIR

    assert len(goal_map.stages(RESULTS_DIR / "directed_index")) == 5
    goal_map.draw(tmp_path / "map.png", RESULTS_DIR / "directed_index")
    assert (tmp_path / "map.png").stat().st_size > 10_000
