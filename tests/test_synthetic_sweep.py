import numpy as np
import pandas as pd

from pupilad.synthetic.digit_span import Settings, generate
from pupilad.synthetic.sweep import fast_cohort, jobs, run_one, summarise


def test_fast_mode_makes_the_same_people_as_the_full_generator(tmp_path):
    settings = Settings(n_per_group=2, effect_d=1.5, seed=7)
    generate(tmp_path, settings)
    full = pd.read_csv(tmp_path / "ground_truth.tsv", sep="\t", index_col="participant_id")
    _, fast = fast_cohort(Settings(n_per_group=2, effect_d=1.5, seed=7))
    pd.testing.assert_frame_equal(fast.astype(str), full[fast.columns].astype(str))


def test_fast_mode_is_repeatable_and_drops_poor_trackers():
    settings = Settings(n_per_group=10, effect_d=1.0, seed=3)
    first, truth = fast_cohort(settings)
    again, _ = fast_cohort(settings)
    pd.testing.assert_frame_equal(first, again)
    other_noise, _ = fast_cohort(settings, noise_seed=99)
    assert not np.allclose(first["response"].iloc[:50], other_noise["response"].iloc[:50])
    assert set(first["subject"]) == set(truth.index[~truth["poor_tracking"]])
    assert set(first["condition"]) == {"memorize", "listen"}


def test_planted_group_has_more_low_load_effort():
    trials, truth = fast_cohort(Settings(n_per_group=30, effect_d=3.0, seed=4))
    cells = trials.groupby(["subject", "condition", "load"])["response"].mean().unstack(["condition", "load"])
    effort = cells[("memorize", 5)] - cells[("listen", 5)]
    by_group = effort.groupby(truth.loc[effort.index, "group"]).mean()
    assert by_group["planted"] - by_group["healthy"] > 0.4  # planted 3 x 0.226 = 0.68 mm


def test_sweep_grid_and_summary():
    grid = jobs(effects=(0.0, 3.0), sizes=(15,), repeats=2)
    assert len(grid) == 4 and len({seed for *_, seed in grid}) == 4
    runs = pd.DataFrame([run_one(job) for job in grid])
    summary = summarise(runs).set_index("effect_d")
    assert summary.loc[3.0, "cv_auc_median"] > summary.loc[0.0, "cv_auc_median"]
    assert list(summary["repeats"]) == [2, 2]
