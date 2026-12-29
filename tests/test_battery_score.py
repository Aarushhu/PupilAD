import json

import numpy as np
import pandas as pd
import pytest

from pupilad import battery_score
from pupilad.index.lcei import NormativeReference

MM_PER_PX = 0.05


def session(folder, subject="S01", rise=0.0, repeats=4, frame_rate=30.0, seed=0, age=None):
    """Files of a made-up session. `rise` tilts the healthy effort curve (mm, 5 to 13 digits)."""
    rng = np.random.default_rng(seed)
    curve = NormativeReference.from_json(battery_score.REFERENCE).curves["digit_span"]
    cells = [
        (c, load) for _ in range(repeats) for c in ("memorize", "listen") for load in (5, 9, 13)
    ]
    clock, rows, bumps = 5.0, [], []
    for index in rng.permutation(len(cells)):
        condition, load = cells[index]
        onsets = clock + 5.0 + 2.0 * np.arange(load)
        effort = float((curve.design([load]) @ curve.fixed)[0]) + rise * (load - 9) / 8
        bumps.append((onsets[0], onsets[-1], effort if condition == "memorize" else 0.0))
        rows.append(
            {
                "trial": len(rows) + 1,
                "condition": condition,
                "load": load,
                "digits": "1" * load,
                "response": "",
                "n_recalled": round(load * 0.6) if condition == "memorize" else np.nan,
                "digit_onsets": " ".join(f"{t:.4f}" for t in onsets),
            }
        )
        clock = onsets[-1] + 12.0
    times = np.arange(0, clock, 1 / frame_rate)
    mm = 4.0 + rng.normal(0, 0.02, len(times))
    for start, last, size in bumps:
        mm += size * np.interp(times, [start, last, last + 3, last + 6], [0, 1, 1, 0], 0, 0)
    trace = pd.DataFrame({"psychopy_clock_time": times, "pupil_diameter_px": mm / MM_PER_PX})
    trace.to_csv(folder / f"{subject}_pupil_trace.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / f"{subject}_loadspan.csv", index=False)
    (folder / f"{subject}_session.json").write_text(json.dumps({"age": age}))


def run(folder, *extra, subject="S01"):
    battery_score.main(["--subject_id", subject, "--logs_dir", str(folder), *extra])
    return json.loads((folder / f"{subject}_battery_score.json").read_text())


def test_session_with_the_healthy_curve_scores_as_healthy(tmp_path):
    session(tmp_path, age=20)
    result = run(tmp_path, "--mm-per-px", str(MM_PER_PX))
    assert result["lists_kept"] == 24
    assert not result["index"]["outside_healthy_range"]
    assert not result["index"]["flatter_rise_than_healthy"]
    assert result["effort_by_load"]["9"] == pytest.approx(0.367, abs=0.05)
    assert result["warnings"] == []


def test_flatter_rise_moves_the_directed_index_up(tmp_path):
    scores = []
    for name, rise in (("steeper", 0.6), ("same", 0.0), ("flatter", -0.6)):
        folder = tmp_path / name
        folder.mkdir()
        session(folder, rise=rise)
        scores.append(run(folder, "--mm-per-px", str(MM_PER_PX))["index"]["directed"])
    assert scores[0] < scores[1] < scores[2]


def test_pixels_without_a_scale_give_effort_but_no_index(tmp_path):
    session(tmp_path)
    result = run(tmp_path)
    assert result["unit"] == "px" and result["index"] is None
    assert result["effort_by_load"]["9"] == pytest.approx(0.367 / MM_PER_PX, abs=1.0)
    assert any("pixels" in warning for warning in result["warnings"])


def test_impossible_scale_is_refused(tmp_path):
    session(tmp_path)
    with pytest.raises(SystemExit, match="median pupil"):
        run(tmp_path, "--mm-per-px", "0.5")


def test_lost_eyes_drop_lists_and_withhold_the_index(tmp_path):
    session(tmp_path)
    path = tmp_path / "S01_pupil_trace.csv"
    trace = pd.read_csv(path)
    trace.loc[trace.index > len(trace) // 4, "pupil_diameter_px"] = np.nan
    trace.to_csv(path, index=False)
    result = run(tmp_path, "--mm-per-px", str(MM_PER_PX))
    assert result["index"] is None
    assert result["dropped"]["too much missing data"] > 10


def test_frozen_screen_drops_that_list(tmp_path):
    session(tmp_path)
    path = tmp_path / "S01_loadspan.csv"
    log = pd.read_csv(path, dtype=str)
    onsets = log.loc[0, "digit_onsets"].split()
    onsets[2] = f"{float(onsets[2]) + 0.5:.4f}"
    log.loc[0, "digit_onsets"] = " ".join(onsets)
    log.to_csv(path, index=False)
    result = run(tmp_path, "--mm-per-px", str(MM_PER_PX))
    assert result["dropped"] == {"digit timing off": 1}


def test_older_person_gets_an_age_warning(tmp_path):
    session(tmp_path, age=70)
    result = run(tmp_path, "--mm-per-px", str(MM_PER_PX))
    assert any("outside the healthy group" in warning for warning in result["warnings"])


def test_missing_files_say_what_to_run(tmp_path):
    with pytest.raises(SystemExit, match="run_task_battery"):
        run(tmp_path)
