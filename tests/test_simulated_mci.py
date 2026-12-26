import numpy as np
import pandas as pd
import pytest

from pupilad.ds003838.preprocess import TRACE_LENGTH
from pupilad.ds003838.simulated_mci import PROFILES_D, plant_subject, profile_mm


def one_person(seed=0):
    rng = np.random.default_rng(seed)
    rows, traces = [], []
    for trial, (condition, load) in enumerate(
        [("memory", 5), ("control", 5), ("memory", 9), ("memory", 13), ("control", 13)], start=1
    ):
        trace = rng.normal(0, 0.2, TRACE_LENGTH).astype(np.float32)
        trace[100:110] = np.nan  # a gap, as after blink removal
        digits = {f"d{k}": rng.normal() for k in range(1, 15)}
        rows.append({"subject": "sub-001", "trial": trial, "condition": condition, "load": load,
                     "keep": True, **digits})
        traces.append(trace)
    return pd.DataFrame(rows), np.array(traces)


def test_zero_change_leaves_trials_and_traces_identical():
    trials, traces = one_person()
    new_trials, new_traces = plant_subject(trials, traces, {5: 0.0, 9: 0.0, 13: 0.0})
    pd.testing.assert_frame_equal(new_trials, trials)
    np.testing.assert_array_equal(new_traces, traces)


def test_change_reaches_full_size_at_the_last_digit_on_memorize_trials_only():
    trials, traces = one_person()
    change = {5: 0.1, 9: 0.07, 13: -0.09}
    new_trials, new_traces = plant_subject(trials, traces, change)
    for i, row in trials.iterrows():
        last = f"d{row['load']}"
        shift = new_trials.loc[i, last] - row[last]
        if row["condition"] == "memory":
            assert shift == pytest.approx(change[row["load"]], abs=1e-6)
            assert new_trials.loc[i, "d1"] - row["d1"] < abs(change[row["load"]]) / 2
        else:
            assert shift == 0
            np.testing.assert_array_equal(new_traces[i], traces[i])


def test_profiles_follow_granholm_2017_directions():
    amnestic, multi = profile_mm("amnestic_mci"), profile_mm("multi_domain_mci")
    assert amnestic[5] > amnestic[9] > amnestic[13] > 0  # extra effort at easy loads
    assert multi[9] < 0 and multi[13] < 0  # effort stops scaling with load
    assert profile_mm("amnestic_mci", 2.0)[5] == pytest.approx(2 * amnestic[5])
    assert set(PROFILES_D) == {"amnestic_mci", "multi_domain_mci"}


def test_lower_recall_drops_the_recall_share_by_about_the_target():
    from pupilad.ds003838.simulated_mci import lower_recall

    loads = np.tile([5, 9, 13], 400)
    trials = pd.DataFrame({"condition": "memory", "load": loads,
                           "n_recalled": np.round(loads * 0.56).astype(float)})
    trials.loc[::4, "condition"] = "control"
    trials.loc[trials["condition"] == "control", "n_recalled"] = np.nan
    lowered = lower_recall(trials, 0.06, np.random.default_rng(0))
    memory = trials["condition"] == "memory"
    before = (trials.loc[memory, "n_recalled"] / trials.loc[memory, "load"]).mean()
    after = (lowered.loc[memory, "n_recalled"] / lowered.loc[memory, "load"]).mean()
    assert before - after == pytest.approx(0.06, abs=0.01)
    assert lowered.loc[~memory, "n_recalled"].isna().all()
    assert (lowered.loc[memory, "n_recalled"] <= trials.loc[memory, "n_recalled"]).all()
