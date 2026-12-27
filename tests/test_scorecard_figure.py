from pupilad.paths import RESULTS_DIR
from pupilad.scorecard_figure import figure, scores


def _scored():
    return {row["row"]: row for row in scores(RESULTS_DIR) if row.get("counts", True)}


def test_scores_match_the_committed_scorecard():
    rows = _scored()
    assert len(rows) == 12
    assert round(rows[2]["now"], 1) == 78.8
    assert round(rows[3]["now"], 2) == 0.64
    assert round(rows[4]["now"], 2) == 0.83
    assert round(rows[6]["now"], 2) == 0.70
    assert round(rows[7]["now"], 3) == 0.117
    assert sum(row["status"] != "short" for row in rows.values()) == 7


def test_rows_10_to_12_show_synthetic_and_real_adni():
    stage2 = [row for row in scores(RESULTS_DIR) if row["row"] >= 10]
    assert len(stage2) == 6
    synthetic = [row for row in stage2 if not row.get("counts", True)]
    assert len(synthetic) == 3 and all(row["status"] == "synthetic" for row in synthetic)
    real = _scored()
    assert real[10]["status"] == "short" and real[11]["status"] == "short"
    assert real[12]["status"] == "met"


def test_status_agrees_with_target():
    for row in scores(RESULTS_DIR):
        better = (row["now"] >= row["target"]) if row["hi"] > row["lo"] else (row["now"] <= row["target"])
        assert better == (row["status"] != "short"), row["row"]


def test_figure_writes_a_png(tmp_path):
    path = tmp_path / "scorecard.png"
    figure(scores(RESULTS_DIR), path)
    assert path.stat().st_size > 10_000
