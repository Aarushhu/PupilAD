import numpy as np
import pandas as pd
import pytest

from pupilad.ds003838.preprocess import MIN_BASELINE_MM
from pupilad.ds003838.quality import person_table, quality_report
from pupilad.preprocessing import baseline_mean, clean_signal, subtract_baseline, values_at
from pupilad.tobii.ingest import clean_pupil_signal, extract_task_features, process_batch
from pupilad.tobii.synthetic import generate_subject_session
from pupilad.validation.lc_score import DEFAULT_COLUMN_MAP, build_feature_table, make_demo_data
from pupilad.webcam.trial_table import add_baseline_change, add_clean_pupil


def recording(seconds=20, rate=60.0, level=4.0):
    times = np.arange(0, seconds, 1 / rate)
    return times, np.full(len(times), level)


def test_short_gap_is_filled_and_long_gap_stays_missing():
    times, values = recording()
    values[(times >= 5) & (times < 5.2)] = np.nan
    values[(times >= 10) & (times < 11)] = np.nan
    signal = clean_signal(times, values, np.zeros(len(times), bool), 60.0)
    assert np.isfinite(signal.values[(signal.times > 4.5) & (signal.times < 5.5)]).all()
    assert np.isnan(signal.values[(signal.times > 10.1) & (signal.times < 10.9)]).all()
    assert signal.valid_fraction < 0.95


def test_spike_marked_invalid_does_not_leak_into_the_signal():
    times, values = recording()
    spike = (times >= 8) & (times < 8.1)
    values[spike] = 1.0
    signal = clean_signal(times, values, spike, 60.0)
    assert np.nanmax(np.abs(signal.values - 4.0)) < 1e-6


def test_fast_noise_is_removed():
    times, values = recording()
    signal = clean_signal(
        times, values + 0.3 * np.sin(2 * np.pi * 15 * times), np.zeros(len(times), bool), 60.0
    )
    middle = signal.values[300:-300]
    assert np.abs(middle - 4.0).max() < 0.01


def test_recording_with_almost_no_data_is_all_missing():
    times, values = recording()
    signal = clean_signal(times, values, times > 0.5, 60.0)
    assert np.isnan(signal.values).all()
    assert signal.valid_fraction == 0.0


def test_values_at_uses_nearest_point_and_is_missing_outside():
    times = np.arange(0, 20, 1 / 60)
    signal = clean_signal(times, 4 + 0.01 * times, np.zeros(len(times), bool), 60.0)
    found = values_at(signal, [-1.0, 10.0, times[-1], 30.0])
    assert np.isnan(found[[0, 3]]).all()
    assert found[1] == pytest.approx(4.1, abs=1e-3)
    assert np.isfinite(found[2])


def test_baseline_rules():
    assert baseline_mean([4.0, 4.2, np.nan]) == pytest.approx(4.1)
    assert np.isnan(baseline_mean([4.0, np.nan, np.nan]))
    assert np.isnan(baseline_mean([]))
    assert np.isnan(baseline_mean([2.0, 2.0], min_baseline=2.3))
    assert baseline_mean([2.3, 2.3], min_baseline=2.3) == pytest.approx(2.3)
    assert subtract_baseline([4.5, 4.0], 4.0).tolist() == [0.5, 0.0]


def test_tobii_pipeline_fills_a_blink_and_filters():
    export = pd.DataFrame(
        {
            "timestamp_ms": np.arange(600) * 1000 / 60,
            "pupil_left_mm": 4.0,
            "pupil_right_mm": 4.2,
            "valid_left": 0,
            "valid_right": 0,
        }
    )
    export.loc[200:215, ["valid_left", "valid_right"]] = 4
    export.loc[200:215, ["pupil_left_mm", "pupil_right_mm"]] = 2.0
    cleaned = clean_pupil_signal(export)
    assert len(cleaned) == len(export)
    assert cleaned["pupil_mm"].to_numpy() == pytest.approx(4.1)


def test_tobii_task_with_small_baseline_is_skipped():
    baseline = pd.DataFrame({"pupil_mm": [2.0] * 10})
    task = pd.DataFrame({"pupil_mm": [2.5] * 10, "timestamp_ms": np.arange(10) * 16.7})
    assert extract_task_features(baseline, task).mean_dilation == pytest.approx(0.5)
    assert np.isnan(extract_task_features(baseline, task, min_baseline_mm=2.3).mean_dilation)


def test_synthetic_session_gives_every_tobii_feature(tmp_path):
    path = tmp_path / "S1.tsv"
    generate_subject_session("S1", "healthy", seed=1).to_csv(path, sep="\t", index=False)
    row = process_batch([path]).iloc[0]
    assert row.notna().all()
    assert 0.3 < row["nback_peak_dilation"] < 1.0


def test_webcam_change_is_measured_from_the_rest_before_the_task():
    clock = np.arange(0, 30, 1 / 30)
    trace = pd.DataFrame(
        {"psychopy_clock_time": clock, "pupil_diameter_px": np.where(clock < 10, 20.0, 22.0)}
    )
    trace.loc[450:455, "pupil_diameter_px"] = np.nan
    trace = add_clean_pupil(trace)
    trial = trace[(clock >= 10) & (clock < 20)]
    table = pd.DataFrame(
        {
            "timestamp_s": trial["psychopy_clock_time"] - 10.0,
            "clock_time": trial["psychopy_clock_time"],
            "pupil_clean_px": trial["pupil_clean_px"],
        }
    )
    result = add_baseline_change(table, trace)
    assert result["baseline_px"].iloc[0] == pytest.approx(20.0, abs=0.05)
    assert result["pupil_change_px"].iloc[60:].to_numpy() == pytest.approx(2.0, abs=0.05)


def test_lc_check_has_no_velocity_feature():
    pupil_table, _ = make_demo_data(n_subjects=2, n_trials=2)
    features = build_feature_table(pupil_table, DEFAULT_COLUMN_MAP)
    assert not [name for name in features.columns if "velocity" in name]


def test_quality_table_counts_each_rejection_once():
    trials = pd.DataFrame(
        {
            "subject": "sub-001",
            "complete": [True, True, True, True, False],
            "missing": [0.1, 0.5, 0.1, 0.1, 0.9],
            "baseline_mm": [4.0, 4.0, MIN_BASELINE_MM - 0.1, np.nan, np.nan],
            "small_baseline": [False, False, True, False, False],
            "keep": [True, False, False, False, False],
        }
    )
    quality = pd.DataFrame(
        {
            "subject": ["sub-001"],
            "eye_used": ["left"],
            "valid_frac": [0.9],
            "n_mem_kept": [1],
            "n_ctrl_kept": [0],
            "n_kept": [1],
            "n_trials": [5],
        }
    )
    report = quality_report(trials, quality)
    assert report["trials_by_outcome"] == {
        "kept": 1,
        "too much missing data": 1,
        "small baseline": 1,
        "no baseline": 1,
        "incomplete sequence": 1,
    }
    assert report["cutoffs"]["looser (one third)"]["people"] == 0
    row = person_table(trials, quality).iloc[0]
    assert (row["kept"], row["share_kept"], row["included"]) == (1, 0.2, False)
