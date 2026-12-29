import json
from functools import partial

import numpy as np
import pandas as pd
import pytest

from pupilad import battery_screen as screen


@pytest.fixture(autouse=True)
def few_resamples(monkeypatch):
    """Intervals aren't checked here, so 50 resamples keep the tests fast."""
    for name in ("auc_with_ci", "paired_auc_difference"):
        monkeypatch.setattr(screen, name, partial(getattr(screen, name), n_bootstrap=50))


def write_tables(folder, n=300, effect=1.5, seed=0):
    """Made-up ADNI tables. `effect` lowers patients' scores, in SDs."""
    rng = np.random.default_rng(seed)
    rid = np.arange(1, n + 1)
    dx = np.array(["CN", "MCI", "Dementia"])[rid % 3]
    shift = effect * (rid % 3) / 2
    scores = {"CATANIMSC": 20 - 5 * (shift + rng.normal(size=n))}
    for i in range(1, 6):
        scores[f"AVTOT{i}"] = 8 - 2 * (shift + rng.normal(size=n))
    scores["AVDEL30MIN"] = 8 - 3 * (shift + rng.normal(size=n))
    table = pd.DataFrame({k: np.clip(np.rint(v), 0, 70) for k, v in scores.items()})
    table = table.assign(RID=rid, VISDATE="2015-01-01", DSPANFOR=8, DSPANBAC=rng.integers(4, 9, n))
    table = table.assign(AVTOT6=5, AVDELTOT=12, TRAASCOR=40, TRABSCOR=rng.integers(60, 200, n))
    later = table.assign(VISDATE="2018-01-01", CATANIMSC=0)
    pd.concat([later, table]).to_csv(folder / "NEUROBAT.csv", index=False)
    pd.DataFrame({"RID": rid, "EXAMDATE": "2015-01-10", "DIAGNOSIS": dx}).to_csv(
        folder / "DXSUM.csv", index=False
    )
    pd.DataFrame(
        {
            "RID": rid,
            "PTDOB": "06/1940",
            "PTGENDER": np.where(rng.random(n) < 0.5, "Female", "Male"),
            "PTEDUCAT": rng.integers(8, 20, n),
        }
    ).to_csv(folder / "PTDEMOG.csv", index=False)
    pd.DataFrame(
        {"RID": rid, "EXAMDATE": "2015-02-01", "pT217_F": 0.1 + shift + rng.random(n)}
    ).to_csv(folder / "UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv", index=False)


def test_first_visit_and_locked_split(tmp_path):
    write_tables(tmp_path)
    people = screen.load_people(tmp_path)
    assert len(people) == 300 and (people["date"] == "2015-01-01").all()
    assert people["age"].between(74, 75).all() and set(people["female"]) == {0, 1}
    development, test = screen.split(people)
    assert len(test) == 60 and not set(development.index) & set(test.index)


@pytest.mark.parametrize("effect, low, high", [(1.5, 0.8, 1.0), (0.0, 0.35, 0.65)])
def test_finds_a_planted_effect_and_nothing_when_there_is_none(tmp_path, effect, low, high):
    write_tables(tmp_path, effect=effect)
    screen.main(["--adni-dir", str(tmp_path), "--out", str(tmp_path / "out")])
    result = json.loads((tmp_path / "out" / "development.json").read_text())
    models = result["development"]["impaired_vs_normal"]["models"]
    assert low <= models["upgraded_battery"]["auc"] <= high


def test_locked_people_are_scored_only_once(tmp_path):
    write_tables(tmp_path)
    args = ["--adni-dir", str(tmp_path), "--out", str(tmp_path / "out"), "--run-test"]
    screen.main(args)
    locked = json.loads((tmp_path / "out" / "locked_test.json").read_text())
    assert locked["main_test"]["met"] and locked["tau"]["spearman_rho"] > 0
    with pytest.raises(SystemExit, match="already scored"):
        screen.main(args)
