"""Made-up recordings only."""

import numpy as np
import pandas as pd
import pytest

from pupilad import mci_oddball as mci

STEP_US = 30208


def made_up_person(name, target_extra, seed, trials=60, lost_trials=(), eye_gap=0.0):
    rng = np.random.default_rng(seed)
    base = rng.normal(3.0, 0.3)
    rows = []
    for k in range(trials):
        target = k % 5 == 0
        t = k * 4_000_000 + np.arange(74) * STEP_US
        since = np.arange(74) * STEP_US / 1e6 - 7 * STEP_US / 1e6
        rise = (0.1 + target * target_extra) * np.clip(since, 0, None) / 2
        size = base + rise + rng.normal(0, 0.05) + rng.normal(0, 0.01, 74)
        lost = k in lost_trials
        rows.append(
            pd.DataFrame(
                {
                    "participant": name,
                    "trial": k + 2,
                    "stimulus": "Target" if target else "Distractor",
                    "epoch": np.where(np.arange(74) < 7, "mask_baseline", "show_word"),
                    "timestamp": t,
                    "leftEyePupilSize": np.where(lost, -1, size),
                    "rightEyePupilSize": np.where(lost, -1, size + eye_gap),
                    "leftEyeValidity": 4 * lost,
                    "rightEyeValidity": 4 * lost,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def cohort(extra, n=8):
    return pd.concat([made_up_person(f"S{i}", extra, i) for i in range(n)], ignore_index=True)


def test_good_trials_are_kept_and_the_planted_difference_is_recovered():
    trials, courses = mci.process(cohort(0.2))
    assert trials["kept"].all()
    assert courses.shape == (len(trials), 67)
    assert mci.person_difference(trials).mean() == pytest.approx(0.2, abs=0.03)


def test_no_planted_difference_gives_about_zero():
    trials, _ = mci.process(cohort(0.0))
    assert abs(mci.person_difference(trials).mean()) < 0.03


def test_lost_trials_are_rejected_and_not_filled_from_neighbours():
    trials, courses = mci.person_trials(made_up_person("S1", 0.2, 1, lost_trials=(3, 4)))
    assert set(trials.loc[~trials["kept"], "trial"]) == {5, 6}
    assert np.isnan(courses[3]).all()


def test_missing_first_half_is_rejected():
    person = made_up_person("S1", 0.2, 1)
    first_half = (person["trial"] == 10) & (person.groupby("trial").cumcount() < 37)
    person.loc[first_half, ["leftEyeValidity", "rightEyeValidity"]] = 4
    trials, _ = mci.person_trials(person)
    assert list(trials.loc[~trials["kept"], "trial"]) == [10]


def test_one_eye_is_enough():
    person = made_up_person("S1", 0.2, 1)
    person["leftEyeValidity"] = 4
    trials, _ = mci.person_trials(person)
    assert trials["kept"].all()


def test_people_with_too_few_trials_are_left_out():
    good = made_up_person("good", 0.2, 1)
    bad = made_up_person("bad", 0.2, 2, lost_trials=range(40))
    trials, _ = mci.process(pd.concat([good, bad], ignore_index=True))
    assert list(mci.included_people(trials)) == ["good"]


def test_agreement_is_one_with_itself():
    trials, _ = mci.process(cohort(0.2))
    difference = mci.person_difference(trials)
    assert mci.agreement(difference, difference)["pearson_r"] == pytest.approx(1)
