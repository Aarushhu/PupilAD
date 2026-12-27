import numpy as np
import pandas as pd

from pupilad.stage2.adni import analyse, drugs_at, load_good_sleep, load_ptau_change


def test_change_is_per_year_and_needs_a_year_of_follow_up(tmp_path):
    pd.DataFrame(
        {
            "RID": [1, 1, 2, 2],
            "EXAMDATE": ["2018-01-01", "2020-01-01", "2018-01-01", "2018-06-01"],
            "pT217_F": [0.1, 0.2, 0.1, 0.2],
        }
    ).to_csv(tmp_path / "UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv", index=False)
    table = load_ptau_change(tmp_path)
    assert table.index.tolist() == [1]
    assert np.isclose(table.loc[1, "change_per_year"], np.log(2) / 2, atol=1e-3)


def test_only_drugs_taken_at_the_first_draw_count():
    anchors = pd.DataFrame({"date": pd.Timestamp("2018-06-01")}, index=[1, 2, 3, 4])
    meds = pd.DataFrame(
        {
            "RID": [1, 2, 3],
            "VISDATE": ["2018-06-01", "2018-06-01", "2020-06-01"],
            "CMMED": ["Lipitor", "Lipitor", "Lipitor"],
            "CMMEDO": [np.nan] * 3,
            "CMBGNYR_DRVD": [2010, 2010, 2019],
            "CMENDYR_DRVD": [np.nan, 2015, np.nan],
        }
    )
    statin = drugs_at(anchors, meds)["statin"]
    assert statin.loc[1] == 1  # a blank "other" field must not hide the name
    assert statin.loc[2] == 0  # stopped before the draw
    assert statin.loc[[3, 4]].isna().all()  # no record by the draw: unknown


def test_an_exposure_nobody_has_is_sent_to_published_effects():
    rng = np.random.default_rng(0)
    from pupilad.stage2.adni import COVARIATES, DRUGS

    people = pd.DataFrame({c: rng.normal(size=120) for c in COVARIATES})
    for drug in DRUGS:
        people[drug] = 0.0
    people["change_per_year"] = rng.normal(size=120)
    result = analyse(people, "atomoxetine")
    assert not result["row11_enough_people"] and "published" in result["action"]


def test_sleep_reads_both_the_word_and_the_code_tables(tmp_path):
    pd.DataFrame({"RID": [1, 2], "EXAMDATE": ["2018-06-01"] * 2, "NPIK": ["No", "Yes"]}).to_csv(
        tmp_path / "NPI.csv", index=False
    )
    pd.DataFrame({"RID": [3, 4, 5], "VISDATE": ["2018-06-01"] * 3, "NPIK": [0, 1, 2]}).to_csv(
        tmp_path / "NPIQ.csv", index=False
    )
    anchors = pd.DataFrame(
        {"date": pd.Timestamp("2018-06-01")}, index=pd.Index([1, 2, 3, 4, 5], name="RID")
    )
    sleep = load_good_sleep(anchors, tmp_path).reindex(anchors.index)
    assert sleep.loc[[1, 2, 3, 4]].tolist() == [1, 0, 1, 0]
    assert np.isnan(sleep.loc[5])
