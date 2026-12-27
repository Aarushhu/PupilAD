from pupilad.paths import RESULTS_DIR
from pupilad.scorecard_figure import figure, scores


def test_scores_match_the_committed_scorecard():
    rows = {row["row"]: row for row in scores(RESULTS_DIR)}
    assert len(rows) == 12
    assert round(rows[2]["now"], 1) == 78.8
    assert round(rows[3]["now"], 2) == 0.64
    assert round(rows[4]["now"], 2) == 0.83
    assert round(rows[6]["now"], 2) == 0.70
    assert round(rows[7]["now"], 3) == 0.117
    assert rows[10]["now"] < 0.1
    assert rows[11]["now"] >= 50
    assert round(rows[12]["now"], 2) == 0.88
    assert sum(row["status"] != "short" for row in rows.values()) == 9


def test_status_agrees_with_target():
    for row in scores(RESULTS_DIR):
        better = (row["now"] >= row["target"]) if row["hi"] > row["lo"] else (row["now"] <= row["target"])
        assert better == (row["status"] != "short"), row["row"]


def test_figure_writes_a_png(tmp_path):
    path = tmp_path / "scorecard.png"
    figure(scores(RESULTS_DIR), path)
    assert path.stat().st_size > 10_000
