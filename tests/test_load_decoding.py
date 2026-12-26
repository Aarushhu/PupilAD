import numpy as np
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
