import numpy as np
import pandas as pd
import pytest

from pupilad.ds003838.events import digit_events, is_complete_sequence
from pupilad.synthetic.digit_span import EFFECT_COV_MM2, Settings, generate


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    generate(out, Settings(n_per_group=1, effect_d=1.0, seed=5))
    return out


def test_same_seed_gives_identical_files(cohort, tmp_path):
    generate(tmp_path, Settings(n_per_group=1, effect_d=1.0, seed=5))
    assert (tmp_path / "checksums.sha256").read_text() == (cohort / "checksums.sha256").read_text()


def test_events_parse_like_ds003838(cohort):
    subject = pd.read_csv(cohort / "raw" / "participants.tsv", sep="\t")["participant_id"][0]
    events = pd.read_csv(
        cohort / "raw" / subject / "pupil" / f"{subject}_task-memory_events.tsv", sep="\t"
    )
    digits = digit_events(events)
    per_trial = digits.groupby("trial")
    assert per_trial.ngroups == 162
    assert all(is_complete_sequence(group) for _, group in per_trial)
    first = per_trial.first()
    assert (first["condition"] == "memory").sum() == 108
    assert first.groupby("load").size().to_dict() == {5: 54, 9: 54, 13: 54}


def test_only_the_planted_group_carries_the_effect(cohort):
    truth = pd.read_csv(cohort / "ground_truth.tsv", sep="\t").set_index("group")
    expected = np.sqrt(EFFECT_COV_MM2[0][0])
    assert truth.loc["healthy", "planted_extra_mm_at_load_5"] == 0
    assert truth.loc["planted", "planted_extra_mm_at_load_5"] == pytest.approx(expected, abs=1e-4)


def test_samples_look_like_pupil_labs_exports(cohort):
    samples = pd.read_parquet(next((cohort / "slim").glob("*.parquet")))
    assert list(samples.columns) == ["t", "eye", "conf", "diam", "blink"]
    assert set(samples["eye"]) == {0, 1}
    assert samples["t"].is_monotonic_increasing
    rate = 1 / np.median(np.diff(samples.loc[samples["eye"] == 1, "t"]))
    assert rate == pytest.approx(120, rel=0.01)
    assert 0 < samples["blink"].mean() < 0.15


def test_checksums_verify_and_text_files_use_lf(cohort):
    """The listed hashes must match the files, and no text file may depend on the OS line ending."""
    import hashlib

    raw = (cohort / "checksums.sha256").read_bytes()
    assert b"\r" not in raw
    for line in raw.decode().splitlines():
        digest, name = line.split("  ", 1)
        data = (cohort / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        if not name.endswith(".parquet"):
            assert b"\r" not in data, name
