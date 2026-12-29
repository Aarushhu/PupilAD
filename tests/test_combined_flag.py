import numpy as np
import pandas as pd

from pupilad import combined_flag as flag


def test_drawn_pupil_has_the_planted_shift_and_overlap():
    rng = np.random.default_rng(0)
    groups = np.repeat(["CN", "MCI"], 20000)
    scores = rng.normal(size=40000) + (groups == "MCI")
    pupil = flag.draw_pupil(scores, groups, {"MCI": 0.46}, 0.35, rng)
    cn, mci = groups == "CN", groups == "MCI"
    assert abs(pupil[mci].mean() - pupil[cn].mean() - 0.46) < 0.04
    assert abs(np.corrcoef(pupil[cn], scores[cn])[0, 1] - 0.35) < 0.03
    assert abs(pupil[cn].std() - 1) < 0.03


def test_matching_uses_the_closest_mmse():
    donors = pd.DataFrame({"mmse": [20] * 24 + [29] * 24, "rise_backward": [0.4] * 24 + [1.3] * 24})
    pupil = flag.match_pupil([21, 28], donors, np.random.default_rng(0))
    assert pupil.tolist() == [0.4, 1.3]


def people(n=240):
    rng = np.random.default_rng(1)
    dx = np.tile(["CN", "MCI", "Dementia"], n // 3)
    sick = np.tile([0, 1, 2], n // 3)
    return pd.DataFrame(
        {
            "diagnosis": dx,
            "age": rng.normal(72, 6, n),
            "female": rng.integers(0, 2, n),
            "education": rng.normal(16, 2, n),
            "animals": 20 - 2 * sick + rng.normal(0, 5, n),
            "words_learned": 40 - 4 * sick + rng.normal(0, 9, n),
            "words_recalled": 7 - sick + rng.normal(0, 4, n),
            "mmse": np.clip(29 - 3 * sick + rng.normal(0, 1, n), 0, 30).round(),
        }
    )


def test_only_an_informative_pupil_helps():
    table = people()
    task = (table, "dementia_vs_normal", "current_battery")
    assert flag.drawn((*task, "hopeful", 0.0, 6, 0))["gain"] > 0.03
    assert flag.drawn((*task, "none", 0.0, 6, 0))["gain"] < 0.01
