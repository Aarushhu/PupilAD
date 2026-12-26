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


def within_people(n, shift, seed, trials=20):
    """Every person has trials of both labels; feature 0 carries the label when shift > 0."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"P{i:03d}" for i in range(n)], trials)
    y = np.tile(np.repeat([0, 1], trials // 2), n)
    X = rng.normal(0, 1, (len(y), 3))
    X += rng.normal(0, 2, (n, 1)).repeat(trials, axis=0)  # person offsets, unrelated to label
    X[:, 0] += shift * y
    return X, y, groups


def test_within_person_design_is_detected_and_keeps_people_together():
    X, y, groups = within_people(30, 1.5, seed=1)
    result, _ = evaluate(X, y, groups, n_bootstrap=50, n_permutations=10)
    assert result["design"] == "within_person"
    test = set(result["test_people"])
    assert len(test) == 6 and result["n_observations"]["test"] == 6 * 20
    assert result["cross_validation"]["auc"] > 0.7
    chance = result["cross_validation"]["permutation_test"]
    assert chance["shuffled"] == "within each person"
    assert chance["p_above_chance"] == pytest.approx(1 / 11)


def test_within_person_shuffle_gives_chance():
    X, y, groups = within_people(30, 0.0, seed=2)
    result, _ = evaluate(X, y, groups, n_bootstrap=50, n_permutations=20)
    assert 0.35 < result["cross_validation"]["permutation_test"]["chance_auc_mean"] < 0.65


def test_shuffle_within_people_keeps_each_persons_label_counts():
    from pupilad.evaluation import shuffle_within_people

    _, y, groups = within_people(5, 0.0, seed=3)
    shuffled = shuffle_within_people(y, groups, np.random.default_rng(0))
    for person in np.unique(groups):
        assert shuffled[groups == person].sum() == y[groups == person].sum()
    assert not np.array_equal(shuffled, y)


def test_paired_auc_difference_finds_a_better_score_and_not_an_equal_one():
    from pupilad.evaluation import paired_auc_difference

    rng = np.random.default_rng(4)
    groups = np.repeat([f"P{i:02d}" for i in range(40)], 10)
    y = np.tile([0, 1], 200)
    weak = rng.normal(0, 1, 400) + 0.3 * y
    strong = weak + 1.0 * y
    better = paired_auc_difference(y, strong, weak, groups, n_bootstrap=300)
    assert better["difference"] > 0.1 and better["p_a_not_better"] < 0.01
    same = paired_auc_difference(y, weak, weak, groups, n_bootstrap=300)
    assert same["difference"] == 0 and same["p_a_not_better"] == 1.0


def test_logistic_model_fills_missing_values():
    from pupilad.evaluation import logistic_model

    X = np.array([[0.0, 1.0], [1.0, np.nan], [0.2, 0.9], [0.9, 0.1]] * 5)
    y = np.array([0, 1, 0, 1] * 5)
    assert logistic_model().fit(X, y).predict_proba(X).shape == (20, 2)
