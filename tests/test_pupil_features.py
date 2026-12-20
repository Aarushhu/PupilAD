import numpy as np
import pandas as pd
import pytest

from pupilad.ds003838.preprocess import (
    BASELINE_S,
    LEFT_EYE_ID,
    OUTPUT_RATE_HZ,
    RIGHT_EYE_ID,
    TRACE_LENGTH,
    CleanTrace,
    trial_asymmetry,
)
from pupilad.ds003838.pupil_features import TRACE_TIMES, digit_span_trial_features
from pupilad.pupil_features import (
    END_DILATION,
    PUPIL_FEATURES,
    TRIAL_FEATURES,
    eye_asymmetry,
    load_slope,
    task_features,
    trial_features,
)

TIMES = np.round(np.arange(-0.5, 12.0, 0.05), 6)


def triangle(peak=0.5, peak_time=8.0, end_time=10.0, recovery_slope=-0.1, baseline=4.0):
    """Rises to `peak`, falls to half of it at `end_time`, then changes at `recovery_slope`."""
    dilation = np.interp(TIMES, [0, peak_time, end_time], [0, peak, peak / 2])
    after = TIMES > end_time
    dilation[after] = peak / 2 + recovery_slope * (TIMES[after] - end_time)
    return baseline + dilation


def extract(diameter, **changes):
    settings = {"task_end_s": 10.0, "recovery_s": 2.0, "end_window_s": 2.0, "valid_ratio": 0.9}
    return trial_features(TIMES, diameter, **{**settings, **changes})


def test_there_are_twelve_features():
    assert len(PUPIL_FEATURES) == len(set(PUPIL_FEATURES)) == 12


def test_known_triangle_gives_known_features():
    features = extract(triangle(), asymmetry=0.02)
    assert features["baseline_mm"] == pytest.approx(4.0)
    assert features["peak_dilation_mm"] == pytest.approx(0.5)
    assert features["latency_to_peak_s"] == pytest.approx(8.0)
    assert features["recovery_slope_mm_s"] == pytest.approx(-0.1)
    assert features["rise_time_s"] == pytest.approx(6.4, abs=0.06)
    assert features["trough_mm"] == pytest.approx(0.0, abs=1e-9)
    assert features["auc_mm_s"] == pytest.approx(0.5 * 8 / 2 + 0.375 * 2, rel=0.01)
    assert features[END_DILATION] == pytest.approx(0.375, abs=0.005)
    assert (features["asymmetry"], features["valid_ratio"]) == (0.02, 0.9)


def test_cv_and_drift_of_a_ramp():
    features = extract(4.0 + 0.03 * np.clip(TIMES, 0, None))
    assert features["drift_mm_s"] == pytest.approx(0.03)
    assert features["cv"] == pytest.approx((0.3 / np.sqrt(12)) / 4.15, rel=0.01)


def test_constriction_has_no_rise_time():
    features = extract(4.0 - 0.03 * np.clip(TIMES, 0, None))
    assert np.isnan(features["rise_time_s"])
    assert features["trough_mm"] == pytest.approx(-0.2985)


def test_missing_samples_are_not_counted_as_zero():
    diameter = 4.0 + 0.3 * (TIMES >= 0)
    complete = extract(diameter)["auc_mm_s"]
    diameter[(TIMES > 2) & (TIMES < 5)] = np.nan
    assert extract(diameter)["auc_mm_s"] == pytest.approx(complete) == pytest.approx(3.0)


def test_mostly_missing_task_gives_nan_but_keeps_baseline():
    diameter = triangle()
    diameter[(TIMES > 1) & (TIMES < 9)] = np.nan
    features = extract(diameter)
    assert features["baseline_mm"] == pytest.approx(4.0)
    assert np.isnan(features["peak_dilation_mm"]) and np.isnan(features["drift_mm_s"])
    assert np.isfinite(features["recovery_slope_mm_s"])


def test_missing_baseline_gives_nan():
    diameter = triangle()
    diameter[TIMES < 0] = np.nan
    features = extract(diameter)
    assert all(np.isnan(features[name]) for name in TRIAL_FEATURES[:9])


def test_eye_asymmetry_sign_and_overlap():
    assert eye_asymmetry([4.2, 4.2, np.nan], [3.8, 3.8, 3.8]) == pytest.approx(0.1)
    assert np.isnan(eye_asymmetry([4.0, np.nan, np.nan], [4.0, 4.0, 4.0]))


def test_trial_asymmetry_aligns_eyes_on_different_clocks():
    digits = pd.DataFrame({"time": 10.0 + 2.0 * np.arange(5), "load": 5})

    def eye(start, diameter):
        times = np.arange(start, 30, 1 / OUTPUT_RATE_HZ)
        return CleanTrace(times, np.full(len(times), diameter), np.zeros(len(times)), 1.0)

    both = {LEFT_EYE_ID: eye(0.0, 4.2), RIGHT_EYE_ID: eye(0.013, 3.8)}
    assert trial_asymmetry(both, digits) == pytest.approx(0.1)
    assert np.isnan(trial_asymmetry({LEFT_EYE_ID: both[LEFT_EYE_ID]}, digits))


def test_load_slope_weights_loads_equally():
    trials = pd.DataFrame({"load": [5, 5, 5, 9, 13], END_DILATION: [0.1, 0.1, 0.1, 0.18, 0.26]})
    assert load_slope(trials) == pytest.approx(0.02)
    assert np.isnan(load_slope(trials[trials["load"] == 5]))


def digit_span_data(gain_per_load):
    rows, traces = [], []
    trial_number = 0
    for condition, gain in gain_per_load.items():
        for load in (5, 9, 13):
            trial_number += 1
            end = 2.0 * load
            trace = np.clip(TRACE_TIMES, 0, end) / end * gain * load
            trace[TRACE_TIMES >= end + 2.0] = np.nan
            traces.append(trace)
            rows.append(
                {
                    "subject": "sub-1",
                    "trial": trial_number,
                    "condition": condition,
                    "load": load,
                    "baseline_mm": 4.0,
                    "missing": 0.1,
                    "asymmetry": 0.0,
                    "keep": True,
                }
            )
    return pd.DataFrame(rows), {"sub-1": np.array(traces, dtype=np.float32)}


def test_digit_span_table_has_all_features_and_separates_conditions():
    trials, traces = digit_span_data({"memory": 0.04, "control": 0.01})
    by_trial = digit_span_trial_features(trials, traces)
    assert len(by_trial) == 6 and by_trial.notna().all().all()
    by_person = task_features(by_trial).set_index("condition")
    assert list(by_person.columns[2:]) == list(PUPIL_FEATURES)
    assert by_person["n_trials"].tolist() == [3, 3]
    assert by_person.loc["memory", "load_slope_mm"] > by_person.loc["control", "load_slope_mm"] > 0


def test_rejected_trials_do_not_shift_the_traces():
    trials, traces = digit_span_data({"memory": 0.04, "control": 0.01})
    expected = digit_span_trial_features(trials, traces).iloc[1:].reset_index(drop=True)
    trials.loc[0, "keep"] = False
    pd.testing.assert_frame_equal(digit_span_trial_features(trials, traces), expected)


def test_old_preprocessed_files_give_a_clear_error():
    trials, traces = digit_span_data({"memory": 0.04})
    with pytest.raises(ValueError, match="preprocess"):
        digit_span_trial_features(trials.drop(columns="asymmetry"), traces)


def test_traces_saved_with_the_old_baseline_give_a_clear_error():
    trials, traces = digit_span_data({"memory": 0.04})
    old = {subject: array[:, 90:] for subject, array in traces.items()}
    with pytest.raises(ValueError, match="baseline"):
        digit_span_trial_features(trials, old)


def test_trace_times_cover_the_longest_trial():
    assert len(TRACE_TIMES) == TRACE_LENGTH
    assert TRACE_TIMES[0] == -BASELINE_S and TRACE_TIMES[-1] == pytest.approx(27.95)
