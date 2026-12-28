"""Tests for the tau + pupil simulation, on made-up inputs only."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pupilad.synthetic import digit_span
from pupilad.synthetic.digit_span import Settings
from pupilad.synthetic.sweep import fast_cohort
from pupilad.tau_pupil import pipeline
from pupilad.tau_pupil.inputs import pupil_side, tau_side
from pupilad.tau_pupil.people import correlation, draw, found, regress
from pupilad.tau_pupil.power import SCENARIOS, run


def made_up_adni(n=600, seed=0):
    rng = np.random.default_rng(seed)
    diagnosis = rng.choice(["CN", "MCI", "Dementia"], n, p=[0.5, 0.3, 0.2])
    step = pd.Series(diagnosis).map({"CN": 0, "MCI": 1, "Dementia": 2}).to_numpy()
    table = pd.DataFrame(
        {
            "diagnosis": diagnosis,
            "mmse": np.clip(np.rint(29 - 3 * step + rng.normal(0, 1.5, n)), 0, 30),
            "age": rng.normal(74, 7, n),
            "span": 5 - 0.5 * step + rng.normal(0, 1, n),
        }
    )
    table["log_ptau217"] = -2 + 0.4 * step + 0.01 * (table["age"] - 74) + rng.normal(0, 0.5, n)
    return table


def made_up_patients(seed=1):
    rng = np.random.default_rng(seed)
    ad = np.repeat([1, 0], 24)
    return pd.DataFrame(
        {
            "ad": ad,
            "mmse": 28 - 5 * ad + rng.normal(0, 1, 48),
            "span_backward": 5 - ad + rng.normal(0, 1, 48),
            "rise_backward": 1.2 - 0.8 * ad + rng.normal(0, 0.7, 48),
        }
    )


@pytest.fixture(scope="module")
def inputs():
    return tau_side(made_up_adni()), pupil_side(made_up_patients())


def test_tau_side_recovers_the_planted_regression_and_has_no_person_rows(inputs):
    tau, _ = inputs
    c = tau["log_ptau217_on_diagnosis_mmse_age"]
    assert c["coefficients"]["age"] == pytest.approx(0.01, abs=0.007)
    assert c["residual_sd"] == pytest.approx(0.5, abs=0.04)
    assert sum(g["share"] for g in tau["groups"].values()) == pytest.approx(1)


def test_small_diagnosis_groups_are_never_written():
    table = made_up_adni()
    few = table[table["diagnosis"] == "MCI"].index[9:]
    with pytest.raises(ValueError, match="fewer than 10"):
        tau_side(table.drop(few))


def test_regression_matches_statsmodels(inputs):
    people = draw(*inputs, 0.3, 3, 60, seed=5, span=True)
    for adjust in (False, True):
        estimates, p = regress(people["rise"], people, adjust)
        for k in range(3):
            columns = [people["log_tau"][k], people["dx"][k] == 1, people["dx"][k] == 2]
            columns += [people["mmse"][k], people["age"][k]]
            columns += [people["span"][k]] if adjust else []
            x = sm.add_constant(np.column_stack(columns).astype(float))
            fit = sm.OLS(people["rise"][k], x).fit()
            assert estimates[k] == pytest.approx(fit.params[1])
            assert p[k] == pytest.approx(fit.pvalues[1])


def test_regression_works_when_a_diagnosis_is_missing(inputs):
    people = draw(*inputs, 0.3, 1, 60, seed=5)
    people["dx"] = np.where(people["dx"] == 2, 1, people["dx"])
    estimate, p = regress(people["rise"], people)
    x = np.column_stack([people["log_tau"][0], people["dx"][0] == 1, people["mmse"][0], people["age"][0]])
    fit = sm.OLS(people["rise"][0], sm.add_constant(x.astype(float))).fit()
    assert estimate[0] == pytest.approx(fit.params[1])
    assert p[0] == pytest.approx(fit.pvalues[1])


def test_adjusted_result_is_the_same_in_every_scenario(inputs):
    p = [
        regress(people["rise"], people)[1]
        for gap, slope in SCENARIOS
        for people in [draw(*inputs, 0.3, 5, 100, 2, gap, slope)]
    ]
    for other in p[1:]:
        np.testing.assert_allclose(other, p[0], rtol=1e-6)


def test_spread_of_the_rise_and_the_shared_link_through_diagnosis(inputs):
    tau, pupil = inputs
    people = draw(tau, pupil, 0.0, 200, 400, 3, "large")
    normal = people["dx"] == 0
    assert people["rise"][normal].std() == pytest.approx(pupil["within_group_sd_mm"], rel=0.05)
    r, _ = correlation(people)
    estimate, _ = regress(people["rise"], people)
    assert np.median(r) < -0.1  # linked through diagnosis even with no planted link
    assert abs(np.median(estimate)) < 0.02


def test_found_counts_only_the_planted_direction_when_a_link_is_planted():
    estimate, p = np.array([-1.0, 1.0, -1.0]), np.array([0.01, 0.01, 0.2])
    assert found(estimate, p, 0.3).tolist() == [True, False, False]
    assert found(estimate, p, 0.0).tolist() == [True, True, False]


def test_power_run_on_a_small_grid(inputs):
    result = run(*inputs, sizes=(50, 200), n_studies=300)
    power = {(c["strength"], c["n_people"]): c["share_found"] for c in result["cells"]}
    assert result["false_alarms"]["pooled"] < 0.1
    assert power["strong", 200] > 0.99
    assert power["strong", 50] > power["medium", 50] > power["weak", 50]
    assert result["estimate_check"]["met"]


def test_fast_mode_adds_the_change_at_every_load():
    settings = Settings(n_per_group=2, effect_d=0.0, seed=9)
    _, before = fast_cohort(settings)
    _, after = fast_cohort(settings, extra_mm=[0.0, 0.5, -0.5, 1.0])
    for load in (5, 9, 13):
        column = f"true_mem_minus_ctrl_end_{load}"
        np.testing.assert_allclose(after[column] - before[column], [0, 0.5, -0.5, 1.0], atol=2e-4)


def test_full_recordings_use_the_same_people_as_fast_mode(tmp_path, monkeypatch):
    # Shorten the session; the person-level draws come before the timeline.
    settings = Settings(n_per_group=1, effect_d=0.0, seed=9)
    _, fast = fast_cohort(settings, extra_mm=[0.4, -0.3])
    monkeypatch.setattr(digit_span, "BLOCKS", 1)
    rows = [pipeline.write_person((tmp_path, 9, i, c)) for i, c in ((1, 0.4), (2, -0.3))]
    for _, truth in rows:
        expected = fast.loc[truth["participant_id"]]
        for name in ("true_mem_minus_ctrl_end_5", "true_mem_minus_ctrl_end_13", "poor_tracking"):
            assert truth[name] == expected[name]


def test_pipeline_finds_a_strong_link_with_the_signed_measures(inputs):
    result = pipeline.fast_study((*inputs, "strong", 0, "planned"))
    assert result["n_scored"] < pipeline.N_PEOPLE  # poor trackers are left out
    assert result["mean_effort"]["r_with_true_rise"] > 0.8
    assert result["mean_effort"]["coefficient"] < 0
