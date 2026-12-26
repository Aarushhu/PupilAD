import numpy as np

from pupilad.stage2.synthetic import MIN_PER_ARM, analyse, generate, smd


def test_smd_is_zero_for_identical_groups_and_one_for_a_one_sd_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    treated = np.arange(4000) % 2 == 0
    shifted = np.where(treated, x + 1.0, x)
    weights = np.ones(4000)
    assert abs(smd(x, treated, weights)) < 0.1
    assert abs(smd(shifted, treated, weights) - 1.0) < 0.1


def test_generated_cohort_is_reproducible_and_confounded():
    first, effects = generate(600, seed=3)
    second, _ = generate(600, seed=3)
    assert first.equals(second)
    assert effects["placebo"].eq(0).all()
    # Exercise is reported more by younger people: confounding the method must handle.
    assert (
        first.loc[first["exercise"] == 1, "age"].mean()
        < first.loc[first["exercise"] == 0, "age"].mean()
    )


def test_a_rare_intervention_is_routed_to_published_effects():
    people, effects = generate(300, seed=1)
    result = analyse(people, effects, "atomoxetine", n_seeds=2, n_estimators=50)
    assert result["n"]["treated"] < MIN_PER_ARM
    assert not result["row11_enough_people"] and "published" in result["action"]


def test_the_placebo_effect_is_near_zero_and_balance_is_checked():
    people, effects = generate(800, seed=2)
    result = analyse(people, effects, "placebo", n_seeds=2, n_estimators=100)
    low, high = result["average_effect"]["ci95"]
    assert low <= 0 <= high
    assert (
        result["row10_balance"]["max_abs_smd_after"] < result["row10_balance"]["max_abs_smd_before"]
    )
    assert result["row12_stability"]["n_seeds"] == 2
