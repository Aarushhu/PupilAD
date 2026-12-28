"""Longer vs shorter lists (ds008302), on made-up data only."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from pupilad.combined import list_length as ll


def lists(lengths, per_block=10):
    return pd.DataFrame(
        [{"block": b, "length": n, "first_digit": 1.0} for b, n in enumerate(lengths, 1)
         for _ in range(per_block)]
    )


def test_pairs_alternate_and_never_share_a_block():
    assert ll.alternating_pairs([7, 8, 7, 8, 7], 1) == [0, 2 + 1]
    assert ll.alternating_pairs([5, 6, 7, 8], 1) == []  # only goes up: can't be balanced


def test_pairs_balance_length_and_order():
    trials = ll.block_pairs(lists([5, 6, 7, 6, 7, 8, 7, 6, 7]))
    assert len(trials) and (trials.groupby(["y", "second"]).size().nunique() == 1)
    assert (trials.groupby("pair")["length"].nunique() == 2).all()
    assert trials.groupby("block")["pair"].nunique().max() == 1
    assert set(trials["y"]) == {0, 1}


def test_incomplete_or_mixed_blocks_are_not_used():
    trials = lists([7, 8, 7, 6])
    trials.loc[0, "length"] = 6
    assert 1 not in set(ll.block_pairs(trials)["block"])
    assert ll.block_pairs(lists([7, 8, 8, 7], per_block=9)).empty


def test_labels_are_swapped_for_whole_blocks():
    table = ll.made_up_table(0.0, people=4)
    trials = table[table["window"] == "whole"].reset_index(drop=True)
    y = ll.swap_pairs(trials, trials["y"].to_numpy(), np.random.default_rng(0))
    changed = pd.Series(y != trials["y"]).groupby(ll.pair_names(trials)).nunique()
    assert (changed == 1).all() and 0 < (y != trials["y"]).mean() < 1


def test_finds_a_planted_response_and_nothing_when_there_is_none():
    kwargs = dict(n_bootstrap=0, n_shuffles=0)
    planted = ll.run(ll.made_up_table(0.05, people=40), **kwargs)
    nothing = ll.run(ll.made_up_table(0.0, people=40), **kwargs)
    assert planted["cross_validation"]["whole"]["5"]["auc"] > 0.7
    assert nothing["cross_validation"]["whole"]["1"]["auc"] == pytest.approx(0.5, abs=0.04)
    assert planted["order_only_auc"] == pytest.approx(0.5, abs=0.03)
    assert planted["test"] == "locked" and planted["n_people"] == {"train": 32, "test": 8}


def test_reads_a_recording_in_the_dataset_format(tmp_path):
    """A made-up recording: the pupil grows 0.1 mm with every digit; one eye is lost for a while."""
    events, first, t = [], [], 1.0
    for length in (3, 4, 5, 4):
        events.append((t, 0, "new_block", "90"))
        for _ in range(10):
            events.append((t, 0, "block_onset", str(100 + length)))
            first.append((t + 2, length))
            for d in range(length):
                events.append((t + 2 + 2 * d, 0, "digit", f"0{d + 1}0{length}1"))
            t += 2 + 2 * length + 4
    time = np.arange(0, t, 1 / 120)
    size = np.full(len(time), 3.0)
    for digit, length in first:
        start = digit + 0.3  # a real pupil needs at least 0.2 s to react
        during = (time >= start) & (time < start + 2 * length)
        size[during] += 0.1 * (np.floor((time[during] - start) / 2) + 1)
    beh = tmp_path / "sub-001" / "beh"
    beh.mkdir(parents=True)
    for eye, offset in ((1, 0.0), (2, 0.004)):
        confidence = np.where((eye == 1) & (time > 20) & (time < 60), 0.0, 1.0)
        stem = beh / f"sub-001_task-memory_recording-eye{eye}"
        samples = pd.DataFrame([time + offset, time, time, size, size, confidence]).T
        for name, frame in (("physio", samples), ("physioevents", pd.DataFrame(events))):
            with gzip.open(f"{stem}_{name}.tsv.gz", "wt", newline="") as f:
                frame.to_csv(f, sep="\t", header=False, index=False)
        columns = ["timestamp", "x_coordinate", "y_coordinate", "pupil_size", "pupil_size_px"]
        (beh / f"{stem.name}_physio.json").write_text(json.dumps({"Columns": [*columns, "confidence"]}))
        # A resting recording in the same folder must be ignored.
        (beh / f"sub-001_task-rest_recording-eye{eye}_physio.tsv.gz").write_bytes(b"not memory")
    table = pd.DataFrame(ll.person_rows(tmp_path / "sub-001"))
    assert table["kept"].all() and table["pair"].nunique() == 2
    peak = table.groupby(["window", "pair", "y"])["peak"].mean()
    for pair, shorter in ((0, 3), (1, 4)):
        assert peak["whole", pair, 0] == pytest.approx(0.1 * shorter, abs=0.03)
        assert peak["whole", pair, 1] == pytest.approx(0.1 * (shorter + 1), abs=0.03)
        assert peak["same_time", pair, 1] == pytest.approx(0.1 * shorter, abs=0.03)
