import numpy as np
import pytest
import pandas as pd

from pupilad.ds003838.load_decoding import FEATURE_SETS, run
from pupilad.pupil_features import TRIAL_FEATURES


def fake_trials(n_people=25, trials=24, seed=0):
    """Memorize trials have more drift; peak dilation carries only a little of it."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_people):
        for t in range(trials):
            memory = t % 3 != 0  # 2 memorize : 1 listen, as in ds003838
            row = {f: rng.normal() for f in TRIAL_FEATURES}
            row["drift_mm_s"] += 1.5 * memory
            row["peak_dilation_mm"] += 0.2 * memory
            row["rise_time_s"] = np.nan if rng.random() < 0.3 else row["rise_time_s"]
            rows.append(
                {"subject": f"sub-{p:03d}", "trial": t, "condition": "memory" if memory else "control",
                 "load": (5, 9, 13)[(t // 3) % 3], **row}
            )
    trials_table = pd.DataFrame(rows)
    trials_table["y"] = (trials_table["condition"] == "memory").astype(int)
    return trials_table


def test_main_set_leaves_out_baseline_and_data_quality():
    assert "baseline_mm" not in FEATURE_SETS["evoked"]
    assert "valid_ratio" not in FEATURE_SETS["evoked"]
    assert FEATURE_SETS["peak_dilation"] == ["peak_dilation_mm"]


def test_rows_4_and_7_on_a_planted_difference():
    row4, row7 = run(fake_trials(), n_bootstrap=100, n_permutations=10)
    main = row4["feature_sets"]["evoked"]
    assert main["design"] == "within_person"
    assert main["cross_validation"]["auc"] > 0.8 and row4["met"]
    assert set(main["auc_by_load"]) == {5, 9, 13}
    assert row7["difference"] > 0.05 and row7["p_a_not_better"] < 0.05 and row7["met"]


def test_trial_blocks_average_within_person_and_condition():
    from pupilad.ds003838.load_decoding import trial_blocks

    y = np.array([1] * 7 + [0] * 4 + [1] * 5)
    groups = np.array(["A"] * 11 + ["B"] * 5)
    scores = np.where(groups == "A", 0.2, 0.9) + 0.1 * y
    by, bs, bg = trial_blocks(y, scores, groups, k=3)
    # A: 7 memorize -> 2 sets, 4 listen -> 1 set; B: 5 memorize -> 1 set. Leftovers dropped.
    assert sorted(zip(bg, by)) == [("A", 0), ("A", 1), ("A", 1), ("B", 1)]
    np.testing.assert_allclose(bs[(bg == "A") & (by == 1)], 0.3)
    np.testing.assert_allclose(bs[bg == "B"], 1.0)


def test_multi_trial_one_trial_sets_match_single_trial_auc():
    from pupilad.ds003838.load_decoding import multi_trial

    trials = fake_trials()
    result = multi_trial(trials, block_sizes=(1, 4), n_bootstrap=50, n_permutations=5)
    row4, _ = run(trials, n_bootstrap=50, n_permutations=0)
    single = row4["feature_sets"]["evoked"]["cross_validation"]["auc"]
    assert result["by_block_size"][1]["auc"] == pytest.approx(single)
    assert result["by_block_size"][4]["auc"] >= result["by_block_size"][1]["auc"]
