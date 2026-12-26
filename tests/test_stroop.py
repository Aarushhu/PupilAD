import numpy as np
import pandas as pd

from pupilad.stroop.loaders import MM_PER_UNIT, block_map, parse_sample_report
from pupilad.stroop.preprocess import block_means, file_blocks
from pupilad.stroop.replicate import effect_tests, person_effects, wide_cells


def test_block_map_matches_the_authors_r_script():
    for task in ("SNI", "DTB", "STB", "SLR"):
        mapping = block_map(task)
        assert sorted(np.bincount(mapping[1:])[1:]) == [5] * 12  # every block has 5 items
    assert list(np.flatnonzero(block_map("STB") == 1)) == [1, 7, 13, 19, 25]
    assert list(np.flatnonzero(block_map("STB") == 2)) == [31, 37, 43, 49, 55]
    assert list(np.flatnonzero(block_map("DTB") == 2)) == [16, 19, 22, 25, 28]
    assert list(np.flatnonzero(block_map("SLR") == 12)) == [56, 57, 58, 59, 60]


def test_parse_reads_comma_decimals_missing_values_and_one_eye():
    raw = pd.DataFrame(
        {
            "RECORDING_SESSION_LABEL": ["sym1", "sym1", "sym2"],
            "TRIAL_INDEX": ["2", "2", "2"],
            "LEFT_INTEREST_AREA_ID": [".", ".", "7"],
            "LEFT_IN_BLINK": [".", ".", "1"],
            "LEFT_PUPIL_SIZE": [".", ".", "4000,00"],
            "RIGHT_INTEREST_AREA_ID": ["20", ".", "."],
            "RIGHT_IN_BLINK": ["0", "0", "."],
            "RIGHT_PUPIL_SIZE": ["5208,00", "0,00", "."],
            "IP_START_TIME": ["1000", "1000", "500"],
            "TIMESTAMP": ["1000,00", "1001,00", "1500,00"],
        }
    )
    samples = parse_sample_report(raw)
    assert np.isclose(samples["pupil_mm"][0], 5208 * MM_PER_UNIT)
    assert np.isnan(samples["pupil_mm"][1])  # zero = lost pupil
    assert np.isnan(samples["ia"][1])
    assert list(samples["time_s"]) == [0.0, 0.001, 1.0]
    assert list(samples["blink"]) == [False, False, True]
    assert samples["ia"][2] == 7


def fake_recording(subject, level_mm, seed, n_s=12.0):
    """One SLR-like recording: gaze moves through items 1-60 at a constant pace."""
    rng = np.random.default_rng(seed)
    times = np.arange(0, n_s, 0.001)
    pupil = level_mm + 0.01 * rng.standard_normal(len(times))
    blink = np.zeros(len(times), dtype=bool)
    blink[3000:3150] = True
    return pd.DataFrame(
        {
            "subject": subject,
            "trial": 2,
            "time_s": times,
            "pupil_mm": np.where(blink, np.nan, pupil),
            "blink": blink,
            "ia": np.floor(times / n_s * 60) + 1,
        }
    )


def test_block_means_recover_a_constant_pupil_through_a_blink():
    samples = fake_recording("sym1", 4.0, 0)
    table = block_means(file_blocks(samples, "SLR", "INC"))
    assert list(table["block"]) == list(range(1, 13))
    assert np.allclose(table["pupil_mm"], 4.0, atol=0.01)
    assert table["valid_fraction"].min() < 1.0  # the blink block lost samples before filling


def test_excluded_people_are_dropped():
    samples = fake_recording("sym46", 4.0, 0)
    assert file_blocks(samples, "SLR", "INC").empty


def fake_blocks(stroop_mm, n_people=30, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_people):
        person = rng.normal(4, 0.5)
        for block in range(1, 13):
            scan = person - 0.01 * block
            values = {
                "SCANINC": scan,
                "SCANCTR": scan,
                "CTR": scan + 0.2 - 0.01 * block,
                "INC": scan + 0.2 - 0.01 * block + stroop_mm + rng.normal(0, 0.02),
            }
            for condition, value in values.items():
                rows.append(
                    {
                        "subject": f"s{p}",
                        "task": "SLR",
                        "condition": condition,
                        "block": block,
                        "pupil_mm": value,
                    }
                )
    return pd.DataFrame(rows)


def test_effects_find_a_planted_stroop_effect_and_not_a_null_one():
    planted = effect_tests(person_effects(wide_cells(fake_blocks(0.03))))
    assert planted["stroop_effect"]["SLR"]["p"] < 0.001
    assert planted["stroop_effect"]["SLR"]["replicated"]
    assert np.isclose(planted["scanning"]["SLR"]["mean_mm"], 0.2 - 0.065 + 0.015, atol=0.01)
    assert planted["time_course"]["SLR"]["mean_mm"] < 0
    null = effect_tests(person_effects(wide_cells(fake_blocks(0.0))))
    assert abs(null["stroop_effect"]["SLR"]["mean_mm"]) < 0.01
    assert null["stroop_effect"]["SNI"]["n_people"] == 0
