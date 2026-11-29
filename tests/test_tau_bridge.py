import numpy as np
import pandas as pd
import pytest

from pupilad.adni.loaders import first_draw_per_participant, nearest_visit
from pupilad.stats import partial_spearman_effect


def dates(*values):
    return pd.to_datetime(list(values))


def test_first_draw_keeps_earliest_valid_sample_per_participant():
    table = pd.DataFrame(
        {
            "RID": [1, 1, 2, 2],
            "EXAMDATE": ["2020-05-01", "2019-01-01", "2021-01-01", "2018-01-01"],
            "pT217_F": [0.4, 0.2, 0.3, np.nan],
        }
    )
    first = first_draw_per_participant(table, "pT217_F").set_index("RID")
    assert first.loc[1, "pT217_F"] == 0.2
    assert first.loc[2, "pT217_F"] == 0.3


def test_nearest_visit_picks_closest_within_window_and_drops_far_visits():
    anchors = pd.DataFrame({"RID": [1, 2], "date": dates("2020-01-01", "2020-01-01")})
    visits = pd.DataFrame(
        {
            "RID": [1, 1, 2],
            "date": dates("2020-03-15", "2020-01-20", "2020-06-01"),
            "value": [25, 28, 30],
        }
    )
    matched = nearest_visit(anchors, visits, window_days=90)
    assert matched.loc[1] == 28
    assert 2 not in matched.index


def test_partial_spearman_removes_shared_covariate():
    rng = np.random.default_rng(0)
    age = rng.normal(size=400)
    x = age + rng.normal(scale=0.3, size=400)
    y = age + rng.normal(scale=0.3, size=400)
    result = partial_spearman_effect(x, y, age)
    assert abs(result["rho"]) < 0.2
    assert result["n"] == 400


def test_partial_spearman_keeps_direct_association():
    rng = np.random.default_rng(1)
    age = rng.normal(size=400)
    x = rng.normal(size=400)
    y = -x + rng.normal(scale=0.5, size=400)
    result = partial_spearman_effect(x, y, age)
    assert result["rho"] == pytest.approx(-0.85, abs=0.1)
    assert result["rho_ci95"][1] < 0
