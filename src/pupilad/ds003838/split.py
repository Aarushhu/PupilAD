"""The pinned locked test people of ds003838.

`pupilad.evaluation.locked_split` draws the test people from whoever is in the table, so a change
in quality control (another baseline window, 30 Hz data) would draw a different nine. The list
drawn for row 4 is therefore saved in `locked_test_people.json` and used for every ds003838
result, whichever people pass quality control.
"""

import json
from pathlib import Path

import numpy as np

LOCKED_TEST_PEOPLE = tuple(
    json.loads(Path(__file__).with_name("locked_test_people.json").read_text(encoding="utf-8"))[
        "test_people"
    ]
)


def pinned_split(people):
    """(development, test) people. Test people who fail quality control are in neither."""
    people = np.unique(np.asarray(people))
    is_test = np.isin(people, LOCKED_TEST_PEOPLE)
    return people[~is_test], people[is_test]
