import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from pupilad.evaluation import (
    auc_with_ci,
    evaluate,
    locked_split,
    metrics_at_threshold,
    person_labels,
    threshold_for_sensitivity,
)


def people(n, shift, seed, trials_per_person=1):
    rng = np.random.default_rng(seed)
    y_person = np.repeat([0, 1], n // 2)
    groups = np.repeat([f"P{i:03d}" for i in range(n)], trials_per_person)
    y = np.repeat(y_person, trials_per_person)
    X = rng.normal(0, 1, (len(y), 3))
    X[:, 0] += shift * y
    return X, y, groups


def test_no_signal_gives_chance_auc_on_average():
    aucs = [
        evaluate(*people(80, 0.0, seed), n_bootstrap=100, n_permutations=0)[0]["cross_validation"][
            "auc"
        ]
        for seed in range(20)
    ]
    assert np.mean(aucs) == pytest.approx(0.5, abs=0.05)


def test_strong_signal_is_found():
    result, _ = evaluate(*people(80, 4.0, seed=1), n_permutations=20)
    assert result["cross_validation"]["auc"] > 0.95
    assert result["cross_validation"]["auc_ci95"][0] > 0.85
    permutation = result["cross_validation"]["permutation_test"]
    assert permutation["p_above_chance"] == pytest.approx(1 / 21)
    assert permutation["chance_auc_mean"] == pytest.approx(0.5, abs=0.1)


def test_locked_test_set_is_untouched_unless_asked():
    data = people(80, 1.0, seed=2)
    closed, _ = evaluate(*data, n_permutations=0)
    opened, _ = evaluate(*data, run_test=True, n_permutations=0)
    assert closed["locked_test"] is None
    assert opened["locked_test"]["auc"] >= 0
    assert closed["test_people"] == opened["test_people"]
    assert closed["n_people"] == {"development": 64, "test": 16}


def test_locked_split_is_stratified_and_repeatable():
    names, labels = person_labels(*people(100, 0.0, seed=3)[1:])
    first = locked_split(names, labels)
    assert np.array_equal(first[1], locked_split(names, labels)[1])
    test_labels = labels[np.isin(names, first[1])]
    assert test_labels.mean() == pytest.approx(0.5)


def test_folds_never_split_a_person():
    X, y, groups = people(40, 1.0, seed=4, trials_per_person=6)
    for train, validation in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(
        X, y, groups
    ):
        assert not set(groups[train]) & set(groups[validation])


def test_person_with_two_labels_is_rejected():
    with pytest.raises(ValueError):
        person_labels([0, 1], ["A", "A"])


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(5)
    y = np.repeat([0, 1], 50)
    scores = rng.normal(0, 1, 100) + y
    threshold = threshold_for_sensitivity(y, scores, 0.85)
    assert metrics_at_threshold(y, scores, threshold)["sensitivity"] >= 0.85


def test_bootstrap_resamples_people_not_trials():
    # Trials from one person share a person-level offset, so they are not independent: resampling
    # people should give a wider interval than treating every trial as independent.
    rng = np.random.default_rng(6)
    groups = np.repeat(np.arange(30), 20)
    y = (groups >= 15).astype(int)
    scores = rng.normal(0, 1, 30)[groups] + 0.5 * y + rng.normal(0, 0.3, len(y))
    narrow = auc_with_ci(y, scores, n_bootstrap=500)["auc_ci95"]
    wide = auc_with_ci(y, scores, groups, n_bootstrap=500)["auc_ci95"]
    assert (wide[1] - wide[0]) > 2 * (narrow[1] - narrow[0])


def test_shuffling_keeps_each_person_on_one_label():
    _, y, groups = people(20, 0.0, seed=7, trials_per_person=5)
    from pupilad.evaluation import shuffle_person_labels

    shuffled = shuffle_person_labels(y, groups, np.random.default_rng(0))
    names, labels = person_labels(shuffled, groups)
    assert labels.sum() == 10
