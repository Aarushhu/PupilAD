import numpy as np
import pandas as pd
import pytest

from pupilad.ds003838.preprocess import thin_samples
from pupilad.evaluation import evaluate
from pupilad.model.nonlinear import NormativeIsolationForest, TraceBiLSTM, gradient_boosting


def test_isolation_forest_flags_people_unlike_the_healthy_reference():
    rng = np.random.default_rng(0)
    healthy, patients = rng.normal(0, 1, (60, 3)), rng.normal(0, 1, (60, 3))
    patients[:, 0] += 3
    X, y = np.vstack([healthy, patients]), np.repeat([0, 1], 60)
    X[0, 1] = np.nan
    result, _ = evaluate(X, y, np.arange(120), model=NormativeIsolationForest(), n_bootstrap=50, n_permutations=0)
    assert result["cross_validation"]["auc"] > 0.75  # unsupervised, so weaker than a classifier


def test_gradient_boosting_finds_an_interaction_a_line_cannot():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (400, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    groups = np.repeat(np.arange(100), 4)
    boosted, _ = evaluate(X, y, groups, model=gradient_boosting(), n_bootstrap=50, n_permutations=0)
    linear, _ = evaluate(X, y, groups, n_bootstrap=50, n_permutations=0)
    assert boosted["cross_validation"]["auc"] > 0.85 > linear["cross_validation"]["auc"] + 0.2


def test_bilstm_learns_a_rising_time_course_with_gaps_and_lengths():
    rng = np.random.default_rng(2)
    n, width = 300, 40
    X = np.full((n, 2 + width), np.nan)
    y = np.repeat([0, 1], n // 2)
    for i in range(n):
        length = rng.choice([20, 30, 40])
        course = rng.normal(0, 0.3, length) + y[i] * np.linspace(0, 1, length)
        course[rng.integers(length)] = np.nan
        X[i, 0], X[i, 1], X[i, 2 : 2 + length] = length, length / 40, course
    model = TraceBiLSTM(epochs=15).fit(X[::2], y[::2])
    p = model.predict_proba(X[1::2])[:, 1]
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[1::2], p) > 0.85


def test_thin_samples_keeps_every_fourth_sample_per_eye():
    t = np.arange(0, 2, 1 / 120)
    samples = pd.concat([pd.DataFrame({"t": t + 0.001 * e, "eye": e, "diam": 4.0}) for e in (0, 1)])
    thinned = thin_samples(samples, 30)
    assert thinned.groupby("eye").size().to_dict() == {0: 60, 1: 60}
    assert np.allclose(np.diff(thinned[thinned.eye == 0]["t"]), 4 / 120)
    assert thin_samples(samples, 120) is samples
    with pytest.raises(ValueError):
        thin_samples(samples, 50)
