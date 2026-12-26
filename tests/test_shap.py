import numpy as np
import pandas as pd

from pupilad.evaluation import logistic_model
from pupilad.explain.shap_row8 import NOT_EFFORT, linear_shap, ranking, run
from pupilad.pupil_features import TRIAL_FEATURES


def test_linear_shap_matches_the_shap_library():
    import shap

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] - 0.5 * X[:, 2] + rng.normal(size=400) > 0).astype(int)
    fitted = logistic_model().fit(X, y)
    ours = linear_shap(fitted, X, X[:20])
    z = fitted[:-1].transform(X)
    library = shap.LinearExplainer(fitted[-1], shap.maskers.Independent(z, max_samples=400))
    assert np.allclose(ours, library.shap_values(z[:20]), atol=1e-6)


def test_a_planted_effort_feature_ranks_first_and_baseline_does_not():
    rng = np.random.default_rng(1)
    rows = []
    for p in range(40):
        for t in range(30):
            memory = t % 3 != 0
            row = {f: rng.normal() for f in TRIAL_FEATURES}
            row["drift_mm_s"] += 1.5 * memory
            rows.append({"subject": f"s{p}", "trial": t, "y": int(memory), **row})
    result, _, _ = run(pd.DataFrame(rows))
    model = result["models"]["logistic_all_trial_features"]
    assert model["top"][0] == "drift_mm_s"
    assert result["test_people_used"] is False
    assert ranking(np.array([[1.0, -3.0]]), ["a", "b"])[0]["feature"] == "b"
    assert set(NOT_EFFORT) <= set(TRIAL_FEATURES)
