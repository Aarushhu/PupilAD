"""Made-up people only; the real file never enters the tests."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from pupilad import patient_pilot as pilot


def made_up_sheet(rise_gap, counting_gap=0.0, n=24, seed=0):
    rng = np.random.default_rng(seed)
    ad = np.repeat([1, 0], n)
    counting = rng.normal(3.0, 0.3, 2 * n) - counting_gap * ad
    rise = rng.normal(1.0, 0.2, 2 * n) - rise_gap * ad
    sheet = pd.DataFrame(
        {
            "group": np.where(ad == 1, "Alzheimer", "Control"),
            "MMSE": rng.normal(28, 1, 2 * n) - 5 * ad,
            "digit.forward": rng.normal(6, 1, 2 * n) - ad,
            "digit.backward": rng.normal(5, 1, 2 * n) - ad,
            "pupil.counting": counting,
            "pupil.forward": counting + rise / 2,
            "pupil.backward": counting + rise,
        }
    )
    return pd.concat([sheet, pd.DataFrame({"group": ["Control"] * 7})], ignore_index=True)


def test_rows_without_data_are_dropped_and_rise_is_backward_minus_counting():
    table = pilot.prepare(made_up_sheet(0.5))
    assert table["ad"].value_counts().to_dict() == {1: 24, 0: 24}
    assert np.allclose(table["rise_backward"], table["backward_mm"] - table["counting_mm"])


def test_half_empty_row_is_an_error():
    sheet = made_up_sheet(0.5)
    sheet.loc[0, "MMSE"] = np.nan
    with pytest.raises(ValueError):
        pilot.prepare(sheet)


def test_planted_smaller_rise_is_found_without_a_setting_warning():
    result = pilot.run(pilot.prepare(made_up_sheet(0.6)), n_bootstrap=100)
    assert result["primary_verdict"] == "met"
    assert result["measures"]["rise_backward"]["cohens_d"] < -2
    assert not result["setting_checks"]["counting_auc_as_high_as_primary"]


def test_setting_difference_alone_is_flagged():
    result = pilot.run(pilot.prepare(made_up_sheet(0.0, counting_gap=1.0)), n_bootstrap=100)
    assert result["primary_verdict"] == "not met"
    assert result["setting_checks"]["counting_auc_as_high_as_primary"]


def test_direction_is_not_flipped():
    result = pilot.run(pilot.prepare(made_up_sheet(-0.6)), n_bootstrap=100)
    assert result["measures"]["rise_backward"]["auc"] < 0.1
    assert result["primary_verdict"] == "not met"


@pytest.mark.parametrize(
    "auc, low, expected",
    [(0.85, 0.7, "met"), (0.84, 0.7, "partly met"), (0.75, 0.6, "partly met"),
     (0.74, 0.6, "not met"), (0.9, 0.5, "not met")],
)
def test_verdict_bands(auc, low, expected):
    assert pilot.verdict(auc, low) == expected


def test_mmse_slope_recovers_a_planted_slope():
    table = pilot.prepare(made_up_sheet(0.6))
    table["rise_backward"] = 0.05 * table["mmse"] - 0.3 * table["ad"]
    assert pilot.mmse_slope(table)["mm_per_mmse_point"] == pytest.approx(0.05)


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(20):
        patients, controls = rng.integers(0, 6, 24), rng.integers(1, 7, 24)
        expected = roc_auc_score(np.repeat([1, 0], 24), -np.concatenate([patients, controls]))
        assert pilot.auc_smaller_is_ad(patients, controls) == pytest.approx(expected)
