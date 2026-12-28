import json

import numpy as np
import pandas as pd

from pupilad.ds003838.split import LOCKED_TEST_PEOPLE, pinned_split
from pupilad.evaluation import evaluate, locked_split
from pupilad.paths import DS003838_RESULTS


def included_people():
    quality = pd.read_csv(DS003838_RESULTS / "qc_by_person.csv")
    return np.sort(quality.loc[quality["included"], "subject"].to_numpy())


def test_pinned_people_are_the_original_draw():
    development, test = pinned_split(included_people())
    original_development, original_test = locked_split(included_people(), None)
    assert list(test) == list(original_test) == list(LOCKED_TEST_PEOPLE)
    assert list(development) == list(original_development)
    row4 = json.loads((DS003838_RESULTS / "row4_load_decoding.json").read_text())
    assert row4["feature_sets"]["evoked"]["test_people"] == list(LOCKED_TEST_PEOPLE)


def test_test_people_do_not_change_with_quality_control():
    people = included_people()
    more = np.append(people, ["sub-900", "sub-901"])
    fewer = people[people != LOCKED_TEST_PEOPLE[0]]
    assert list(pinned_split(more)[1]) == list(LOCKED_TEST_PEOPLE)
    assert list(pinned_split(fewer)[1]) == list(LOCKED_TEST_PEOPLE[1:])
    assert not set(pinned_split(more)[0]) & set(LOCKED_TEST_PEOPLE)


def test_evaluate_leaves_out_given_people():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"P{i:02d}" for i in range(20)], 10)
    y = np.tile([0, 1], 100)
    result, _ = evaluate(
        rng.normal(size=(200, 2)), y, groups, n_bootstrap=20, n_permutations=0,
        test_people=["P03", "P07"],
    )
    assert result["test_people"] == ["P03", "P07"]
    assert result["n_people"] == {"development": 18, "test": 2}
