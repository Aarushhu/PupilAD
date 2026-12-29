"""Pupil vs memory span and LC activity, on made-up data only."""

import numpy as np
import pandas as pd
import pytest

from pupilad import lc_scan
from pupilad import pupil_link as pl
from pupilad.preprocessing import CleanSignal


def trials_of(lengths, gap=30.0):
    rows = [(b, n) for b, n in enumerate(lengths, 1) for _ in range(10)]
    table = pd.DataFrame(rows, columns=["block", "length"])
    return table.assign(first_digit=5.0 + gap * np.arange(len(table)))


def test_span_ignores_the_climb():
    assert pl.memory_span(trials_of([5, 6, 7, 8, 7, 8, 7])) == pytest.approx(np.mean([7, 8, 7]))
    assert np.isnan(pl.memory_span(trials_of([5, 6, 7])))


def test_response_uses_only_lists_of_seven():
    trials = trials_of([6, 7, 8])
    times = np.arange(0, 30 * len(trials) + 30, 0.02)
    values = np.full(len(times), 4.0)
    for t in trials.to_dict("records"):
        during = (times >= t["first_digit"]) & (times < t["first_digit"] + 2 * t["length"])
        values[during] += {6: 9.0, 7: 0.2, 8: 9.0}[t["length"]]
    signal = CleanSignal(times, values, np.zeros(len(times)), 1.0)
    row = pl.pupil_response(signal, trials)
    assert row["n_lists"] == 10
    assert row["response_mm"] == pytest.approx(0.2, abs=0.01)
    assert row["baseline_mm"] == pytest.approx(4.0, abs=0.01)
    assert row["position"] == pytest.approx(2 / 3)


def test_span_link_is_found_when_planted_and_not_made_by_pupil_size():
    rng = np.random.default_rng(0)
    n = 200
    span, baseline = rng.normal(7, 1.2, n), rng.normal(4, 0.7, n)
    # Span and response both follow the baseline here, with no link of their own.
    confounded = pd.DataFrame(
        {"span": span + 2 * baseline, "response_mm": baseline + rng.normal(0, 0.3, n)}
    )
    linked = pd.DataFrame({"span": span, "response_mm": 0.5 * span + rng.normal(0, 0.5, n)})
    for table in (confounded, linked):
        table["baseline_mm"], table["position"] = baseline, rng.random(n)
        table["response_odd"] = table["response_even"] = table["response_mm"]
    assert abs(pl.span_test(confounded)["main_adjusted_for_baseline"]["rho"]) < 0.2
    assert pl.span_test(confounded)["check_unadjusted"]["rho"] > 0.5
    assert pl.span_test(linked)["main_adjusted_for_baseline"]["p"] < 0.001


def test_lc_table_reads_the_right_columns(tmp_path):
    header = [[""] * 14 for _ in range(4)]
    header[3][1:4] = ["ID", "Aging Group", "Gender"]
    header[0][4], header[2][4], header[2][6] = "Pupil ", "Detect TONE", "Detect ISI"
    header[0][8], header[1][8], header[1][12] = "LC ROI", "Left hemisphere", "Right hemisphere"
    header = [row + [""] * 2 for row in header]
    for c in range(4, 16):
        header[3][c] = "CS+" if c % 2 == 0 else "CS-"
    body = [
        ["", "sub-01", "YA", "M", 9, 9, 0.3, 0.1, 1, 5, 2, 6, 3, 7, 4, 8],
        ["", "sub-02", "OA", "F", 9, 9, None, None, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
    sheet = pd.DataFrame(header + body).replace("", np.nan)
    sheet.to_excel(tmp_path / "t.xlsx", header=False, index=False)
    table = pl.read_lc_table(tmp_path / "t.xlsx")
    first = table.iloc[0]
    assert (first["pupil_shock"], first["pupil_safe"]) == (0.3, 0.1)
    assert (first["lc_shock"], first["lc_safe"]) == (2.5, 6.5)
    assert table["older"].tolist() == [0, 1] and np.isnan(table["pupil_shock"][1])


def test_icc_is_one_for_identical_scans_and_low_for_noise():
    rng = np.random.default_rng(0)
    people = rng.normal(size=300)
    assert lc_scan.icc(np.column_stack([people, people])) == pytest.approx(1)
    assert abs(lc_scan.icc(rng.normal(size=(300, 2)))) < 0.15


def test_lc_spot_is_found_beside_the_ventricle():
    window = np.full((100, 100), 100.0)
    window[34:46, 42:58] = 40.0  # ventricle
    window[48:51, 40:43] = window[48:51, 57:60] = 120.0  # an LC on each side, 20% brighter
    assert lc_scan.side_contrasts(window) == pytest.approx([0.2, 0.2], abs=0.02)


def test_chain_figure_never_calls_the_pupil_tau_link_shown(tmp_path):
    from pupilad import chain_figure

    assert chain_figure.links()["direct"][0] == "simulated"
    chain_figure.draw(tmp_path / "chain.png")
    assert (tmp_path / "chain.png").stat().st_size > 10_000
