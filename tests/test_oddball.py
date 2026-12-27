import numpy as np
import pandas as pd

from pupilad.oddball.loaders import NAME, code_types, trial_events
from pupilad.oddball.preprocess import trial_responses
from pupilad.oddball.replicate import analyse, person_means
from pupilad.preprocessing import clean_signal


def test_file_names_parse_for_both_groups():
    young = NAME.match("sub-01_task-activeshock_run-2_eyetrack.edf").groups()
    assert young == ("sub-01", None, "activeshock", "2")
    older = NAME.match("sub-AgoBurn_ses-pre_task-passiveS_run-1_eyetrack.edf").groups()
    assert older == ("sub-AgoBurn", "ses-pre", "passiveS", "1")


def test_trial_events_take_code_onset_and_response():
    messages = [
        (10.0, "111"),
        (10.0, "TRIALID 1"),
        (10.2, "113"),
        (10.26, "116"),
        (10.56, "117"),
        (12.5, "TRIALID 2"),
        (12.7, "115"),
        (12.76, "116"),
        (13.0, "666"),
    ]
    events, shocks = trial_events(messages)
    assert list(events["code"]) == [113, 115]
    assert np.allclose(events["onset_s"], [10.26, 12.76])
    assert np.isclose(events["response_s"][0], 10.56) and np.isnan(events["response_s"][1])
    assert list(shocks) == [13.0]


def test_code_types_put_the_common_code_first():
    codes = np.array([106] * 14 + [108] * 3 + [107] * 3, dtype=float)
    assert list(np.unique(code_types(codes), return_counts=True)[1]) == [14, 3, 3]
    assert code_types(np.array([107.0, 106, 106, 108]))[0] == 2


def test_trial_response_is_the_peak_change_after_onset():
    times = np.arange(0, 10, 0.001)
    pupil = 5000 + 200 * np.exp(-((times - 3.8) ** 2) / 0.1)  # peak 0.8 s after a 3 s onset
    signal = clean_signal(times, pupil, np.zeros(len(times), dtype=bool), 100.0)
    response = trial_responses(signal, np.array([3.0]))
    assert np.isclose(response["baseline"][0], 5000, atol=2)
    assert np.isclose(response["pdr_units"][0], 200, atol=10)


def fake_trials(n_per_group=25, seed=0):
    """Rare tones dilate more when active; threat adds 1%; older adults are 1% smaller."""
    rng = np.random.default_rng(seed)
    rows = []
    for group, offset in (("young", 0.0), ("older", -1.0)):
        for p in range(n_per_group):
            person = rng.normal(0, 0.5)
            for task in ("active", "passive"):
                for threat in (False, True):
                    for t in range(60):
                        stimulus = ("standard",) * 4 + ("rare_2", "rare_3")
                        stimulus = stimulus[t % 6]
                        effect = {"standard": 0, "rare_2": 3, "rare_3": 2}[stimulus]
                        effect *= 1.0 if task == "active" else 0.3
                        value = 5 + person + offset * (stimulus != "rare_2") + effect
                        value += 1.0 * threat + rng.normal(0, 1)
                        rows.append(
                            {
                                "group": group,
                                "subject": f"{group}{p}",
                                "task": task,
                                "threat": threat,
                                "stimulus": stimulus,
                                "pdr_pct": value,
                                "kept": rng.random() > 0.05,
                            }
                        )
    return pd.DataFrame(rows)


def test_analysis_recovers_planted_effects():
    tests, checks, hint = analyse(person_means(fake_trials()))
    assert all(checks.values())
    assert tests["active_age"]["rare_2"]["p"] > 0.05  # no age effect planted for rare_2
    assert hint["likely_target_from_task_relevance"] == "rare_2"


def test_people_with_too_few_kept_tones_are_left_out():
    trials = fake_trials(n_per_group=3)
    trials.loc[trials["subject"] == "young0", "kept"] = False
    assert "young0" not in set(person_means(trials)["subject"])


def test_simulated_ad_lowers_only_the_planted_people_and_tasks():
    from pupilad.oddball.simulated_ad import DAVID_2025_D, FEATURES, person_table, plant

    means = person_means(fake_trials(n_per_group=10))
    table = person_table(means)
    patients = table.index[:5]
    planted = plant(table, patients, 1.0)
    active = ("active", "standard")
    drop = DAVID_2025_D * table[active].std(ddof=1)
    assert np.allclose(planted.loc[patients, active], table.loc[patients, active] - drop)
    assert planted.loc[table.index[5:]].equals(table.loc[table.index[5:]])
    assert planted[("passive", "standard")].equals(table[("passive", "standard")])
    both = plant(table, patients, 1.0, ("active", "passive"))
    assert (
        both.loc[patients, ("passive", "rare_3")] < table.loc[patients, ("passive", "rare_3")]
    ).all()
    assert len(FEATURES) == 6 and np.isclose(DAVID_2025_D, 0.459, atol=0.001)
