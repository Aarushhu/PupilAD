"""The PsychoPy script with a stand-in for PsychoPy: a fake clock and scripted key presses."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_task_battery.py"


class FakePsychopy:
    """Time only moves when the script waits. Drawing the window takes one 60 Hz frame."""

    def __init__(self, keys):
        self.now, self.shown, self.pending, self.keys = 100.0, [], [], keys

    def modules(self):
        fake = self

        def wait(seconds):
            fake.now += seconds

        def wait_keys(maxWait=None, keyList=None, timeStamped=None):
            fake.now += 0.1
            key = fake.keys(fake, keyList)
            if key is None:
                fake.now += (maxWait or 0) - 0.1
                return None
            return [(key, 0.1)] if timeStamped else [key]

        class Text:
            def __init__(self, win, text="", **options):
                self.text = text

            def draw(self):
                fake.pending.append(self.text)

        class Window:
            closed = False

            def __init__(self, **options):
                pass

            def flip(self):
                fake.now += 1 / 60
                fake.shown.append((fake.now, fake.pending))
                fake.pending = []

            def close(self):
                self.closed = True

        class Clock:
            def __init__(self):
                self.start = fake.now

            def getTime(self):
                return fake.now - self.start

        def quit_psychopy():
            raise SystemExit

        core = types.SimpleNamespace(
            getTime=lambda: fake.now, wait=wait, Clock=Clock, quit=quit_psychopy
        )
        event = types.SimpleNamespace(
            waitKeys=wait_keys, getKeys=lambda keys: [], clearEvents=lambda: None
        )
        visual = types.SimpleNamespace(TextStim=Text, Window=Window)
        module = types.ModuleType("psychopy")
        module.core, module.event, module.visual = core, event, visual
        module.gui = types.SimpleNamespace()
        return module


def load_battery(monkeypatch, tmp_path, keys):
    fake = FakePsychopy(keys)
    monkeypatch.setitem(sys.modules, "psychopy", fake.modules())
    spec = importlib.util.spec_from_file_location("run_task_battery", SCRIPT)
    battery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(battery)
    battery.OUTPUT_DIR, battery.RECORD_WEBCAM = tmp_path, False
    battery.random.seed(1)
    return battery, fake


def cooperative(fake, allowed):
    if allowed:
        return allowed[0]
    return "return"


ANSWERS = {
    "Subject ID": "S01",
    "Session": "1",
    "Age": "17",
    "Load span trials per condition": "2",
}


def test_full_battery_saves_every_task(monkeypatch, tmp_path):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    battery.FLUENCY_DURATION_S = 0.1
    battery.ask_session_info = lambda: battery.check_session_info(ANSWERS)
    battery.event.getKeys = lambda keys: []
    with pytest.raises(SystemExit):
        battery.main()
    saved = {path.name for path in tmp_path.iterdir()}
    names = ("loadspan.csv", "nback.csv", "digitspan.csv", "stroop.csv", "markers.csv")
    assert {f"S01_{name}" for name in names} <= saved
    assert json.loads((tmp_path / "S01_session.json").read_text())["age"] == 17


def test_load_span_design_and_timing(monkeypatch, tmp_path):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    battery.event.getKeys = lambda keys: []
    log = types.SimpleNamespace(writerow=lambda row: None)
    rows = battery.run_load_span(battery.visual.Window(), log, 4, lambda rows: None)
    table = pd.DataFrame(rows)
    assert (table.groupby(["condition", "load"]).size() == 4).all() and len(table) == 24
    assert set(table["load"]) == {5, 9, 13}
    for row in rows:
        gaps = np.diff([float(value) for value in row["digit_onsets"].split()])
        assert len(gaps) == row["load"] - 1
        assert np.abs(gaps - 2.0).max() < 0.02
        assert all(a != b for a, b in zip(row["digits"], row["digits"][1:]))
    assert table.loc[table["condition"] == "listen", "n_recalled"].isna().all()


def test_nback_letters_stay_on_schedule_after_a_key_press(monkeypatch, tmp_path):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    log = types.SimpleNamespace(writerow=lambda row: None)
    onsets = [row["onset_time"] for row in battery.run_nback(battery.visual.Window(), log)]
    assert np.diff(onsets) == pytest.approx(battery.NBACK_SOA_S, abs=0.05)


def test_escape_keeps_finished_lists_and_a_crash_is_not_hidden(monkeypatch, tmp_path):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    battery.ask_session_info = lambda: battery.check_session_info(ANSWERS)
    calls = []

    def stop_late(keys):
        calls.append(1)
        return ["escape"] if len(calls) > 40 else []

    battery.event.getKeys = stop_late
    with pytest.raises(SystemExit):
        battery.main()
    assert len(pd.read_csv(tmp_path / "S01_loadspan.csv")) >= 1

    def crash(*_):
        raise RuntimeError("screen lost")

    battery.run_battery = crash
    battery.ask_session_info = lambda: battery.check_session_info({**ANSWERS, "Subject ID": "S02"})
    with pytest.raises(RuntimeError, match="screen lost"):
        battery.main()


@pytest.mark.parametrize(
    "change",
    [{"Subject ID": ""}, {"Subject ID": "a/b"}, {"Age": "old"}]
    + [{"Load span trials per condition": "1"}],
)
def test_bad_session_answers_are_refused(monkeypatch, tmp_path, change):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    with pytest.raises(ValueError):
        battery.check_session_info({**ANSWERS, **change})


def test_existing_session_is_not_overwritten(monkeypatch, tmp_path):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    (tmp_path / "S01_nback.csv").write_text("x")
    with pytest.raises(ValueError, match="already has"):
        battery.check_session_info(ANSWERS)


def test_recall_counts_digits_in_the_right_place(monkeypatch, tmp_path):
    battery, _ = load_battery(monkeypatch, tmp_path, cooperative)
    assert battery.count_recalled(list("47291"), "47391") == 4
    assert battery.count_recalled(list("47291"), "") == 0
