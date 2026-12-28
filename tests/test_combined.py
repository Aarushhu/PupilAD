"""The combined five-dataset pipeline, on made-up data only."""

import numpy as np
import pandas as pd
import pytest

from pupilad.combined import model, sources
from pupilad.combined.features import (
    FEATURES,
    keep_good_people,
    standardise_within_person,
    trial_course,
    window_features,
)
from pupilad.combined.simulated import made_up_tables
from pupilad.ds003838.split import LOCKED_TEST_PEOPLE
from pupilad.preprocessing import CleanSignal


def test_features_dont_depend_on_window_length():
    short = window_features(np.linspace(0, 1, 40))
    long = window_features(np.linspace(0, 1, 400))
    for name in FEATURES:
        assert short[name] == pytest.approx(long[name], abs=0.03)
    assert short["part_5"] > short["part_1"]
    assert short["peak_time_share"] > 0.95


def test_mostly_missing_window_has_no_features():
    course = np.full(40, np.nan)
    course[:10] = 1.0
    assert np.isnan(window_features(course)["peak"])


def test_trial_course_takes_the_right_samples_and_baseline():
    times = np.arange(0, 10, 0.02)
    signal = CleanSignal(times, np.where(times >= 5 - 1e-9, 4.0, 3.0), np.zeros(len(times)), 1.0)
    course, kept = trial_course(signal, 5.0, 7.0, 4.8, 5.0)
    assert kept and len(course) == 100
    assert np.allclose(course, 1.0)


def test_trial_with_little_real_data_is_dropped():
    times = np.arange(0, 10, 0.02)
    invalid = ((times > 5.5) & (times < 7)).astype(float)
    signal = CleanSignal(times, np.full(len(times), 3.0), invalid, 0.8)
    assert not trial_course(signal, 5.0, 7.0, 4.8, 5.0)[1]


def test_trial_past_the_end_of_the_recording_is_dropped():
    times = np.arange(0, 5.5, 0.02)
    signal = CleanSignal(times, np.full(len(times), 3.0), np.zeros(len(times)), 1.0)
    course, kept = trial_course(signal, 5.0, 7.0, 4.8, 5.0)
    assert not kept and len(course) == 100


def small_tables(planted=0.05, people=20, trials=30):
    return keep_good_people(made_up_tables(planted, people=people, trials=trials))


def test_standardising_removes_each_persons_units():
    trials = small_tables()
    z = standardise_within_person(trials)
    bigger = trials.copy()
    bigger[list(FEATURES)] *= 7.0
    assert np.allclose(z, standardise_within_person(bigger))
    assert np.allclose(z.groupby(trials["person"]).mean(), 0, atol=1e-9)


def test_people_with_few_usable_trials_are_left_out():
    trials = made_up_tables(0.05, people=3, trials=30)
    bad = trials["person"].iloc[0]
    trials.loc[(trials["person"] == bad) & (trials["y"] == 1), "kept"] = False
    assert bad not in set(keep_good_people(trials)["person"])


def test_split_is_80_20_in_each_dataset_and_repeatable():
    trials = small_tables()
    test = model.split_people(trials)
    assert np.array_equal(test, model.split_people(trials.sample(frac=1, random_state=1)))
    shares = pd.Series([p.split(":")[0] for p in test]).value_counts()
    assert set(shares) == {4}


def test_locked_digit_span_people_stay_in_the_test_group():
    names = [*LOCKED_TEST_PEOPLE, *(f"sub-9{i:02d}" for i in range(32))]
    trials = pd.DataFrame(
        {"person": [f"digit_span:{n}" for n in names], "dataset": "digit_span", "group": "young"}
    )
    assert set(model.split_people(trials)) == {f"digit_span:{n}" for n in LOCKED_TEST_PEOPLE}


def test_weights_are_equal_across_datasets_people_and_kinds():
    trials = small_tables()
    trials = trials[~((trials["dataset"] == "mci") & (trials["person"] > "mci:made-up-15"))]
    y = trials["y"].to_numpy()
    weights = pd.Series(model.trial_weights(trials, y), index=trials.index)
    assert np.ptp(weights.groupby(trials["dataset"]).sum()) < 1e-9
    one = trials["dataset"] == "nback"
    assert np.ptp(weights[one].groupby([trials["person"][one], trials["y"][one]]).sum()) < 1e-9


def test_no_person_is_in_two_folds_and_every_fold_has_every_dataset():
    trials = small_tables()
    folds = pd.Series(model.person_folds(trials), index=trials.index)
    assert (folds.groupby(trials["person"]).nunique() == 1).all()
    assert (trials["dataset"].groupby(folds).nunique() == 5).all()


def test_scoring_only_the_dataset_name_gives_half():
    # Datasets with different shares of harder trials must not look like real skill.
    rng = np.random.default_rng(0)
    parts = []
    for i, share in enumerate((0.1, 0.8)):
        n = 400
        parts.append(
            pd.DataFrame({"dataset": f"d{i}", "person": np.arange(n) // 20 + 100 * i,
                          "y": (rng.random(n) < share).astype(int), "score": float(i)})
        )
    result = model.score_sets(pd.concat(parts, ignore_index=True), n_bootstrap=0)
    assert result["mean_auc"] == pytest.approx(0.5)
    assert result["overall_curve_auc"] == pytest.approx(0.5)


def test_planted_response_is_found_and_none_is_not():
    aucs = [
        model.cross_validate(small_tables(mm, trials=50), n_bootstrap=0, n_shuffles=0)["by_set_size"]
        for mm in (0.10, 0.0)
    ]
    assert aucs[0]["5"]["mean_auc"] > 0.85
    assert aucs[0]["5"]["mean_auc"] > aucs[0]["1"]["mean_auc"]
    assert abs(aucs[1]["1"]["mean_auc"] - 0.5) < 0.05


def test_set_size_too_big_for_a_dataset_leaves_it_out():
    sets = pd.DataFrame({"dataset": ["a"] * 4 + ["b"] * 2, "person": [1, 1, 2, 2, 3, 3],
                         "y": [0, 1, 0, 1, 0, 0], "score": [0.0, 1, 0, 1, 0, 1]})
    result = model.score_sets(sets, n_bootstrap=5)
    assert list(result["datasets"]) == ["a"] and result["mean_auc"] == 1.0


def test_locked_people_are_not_scored_unless_asked(monkeypatch):
    monkeypatch.setattr(model, "N_SHUFFLES", 3)
    monkeypatch.setattr(model, "cross_validate", lambda train, jobs: {
        "by_set_size": {"1": {"mean_auc": 0.6, "chance": {"p": 0.01}}, "5": {"mean_auc": 0.7}}
    })
    result = model.run(small_tables())
    assert result["test"] == "locked"
    assert result["works_on_real_data"] and not result["good_enough_on_its_own"]


def test_nback_onset_is_the_first_digit_sample_after_each_fixation():
    screen = ["START", "FIXATION", "FIXATION", "DIGIT", "DIGIT", "ITI", "FIXATION", "DIGIT", "IBI"]
    onsets = sources.nback_onsets(screen, np.arange(len(screen)) * 0.5)
    assert onsets.tolist() == [1.5, 3.5]


def test_nback_missing_digit_doesnt_shift_later_trials():
    screen = ["FIXATION", "ITI", "FIXATION", "DIGIT"]
    onsets = sources.nback_onsets(screen, np.arange(4.0))
    assert np.isnan(onsets[0]) and onsets[1] == 3.0


def test_losing_one_eye_doesnt_make_the_trace_jump():
    times = np.arange(0, 20, 1 / 150)
    left, right = np.full(len(times), 4.0), np.full(len(times), 5.0)
    signal = sources.clean_both_eyes(times, [(left, times < 10), (right, times >= 0)])
    inside = signal.values[50:-50]
    assert np.allclose(inside, 4.5, atol=0.01) and signal.valid_fraction > 0.99


def test_nback_people_need_100_trials_not_half():
    trials = made_up_tables(0.05, people=2, trials=300)
    trials = trials[trials["dataset"].isin(["nback", "mci"])].reset_index(drop=True)
    trials["kept"] = trials["trial"] < 120  # 40% kept, more than 100 trials
    assert set(keep_good_people(trials)["dataset"]) == {"nback"}


def test_nback_person_end_to_end(tmp_path):
    rate, n_trials = 150, 12
    kinds = ["target" if i % 3 == 0 else "non-target" for i in range(n_trials)]
    t = np.arange(0, n_trials * 5, 1 / rate)
    in_trial, number = t % 5, (t // 5).astype(int)
    is_digit = in_trial >= 2.5
    rise = np.array([k == "target" for k in kinds])[number] & is_digit
    size = 4.0 + 0.3 * rise * np.clip((in_trial - 3.0) / 0.5, 0, 1)
    pd.DataFrame(
        {"TIME": t, "RPMM": size, "RPMMV": 1, "LPMM": size + 0.4, "LPMMV": (number != 4).astype(int), "USER": np.where(is_digit, "DIGIT", "FIXATION")}
    ).to_csv(tmp_path / "n_back_eye_10000.tsv", sep="\t", index=False)
    behaviour = pd.DataFrame(
        {"subject": 10000, "trial": np.arange(1, n_trials + 1), "trial_type_corrected": kinds}
    )
    rows = pd.DataFrame(sources.nback_person(tmp_path / "n_back_eye_10000.tsv", behaviour))
    assert len(rows) == n_trials and rows["kept"].iloc[:-1].all()
    peaks = rows.groupby("y")["peak"].median()
    assert peaks[1] == pytest.approx(0.3, abs=0.02)
    assert peaks[0] == pytest.approx(0.0, abs=0.02)
