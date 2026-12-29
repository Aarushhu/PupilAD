"""Task scores like the battery's vs diagnosis in ADNI (docs/analysis_plan_battery_screen.md).

No pupil data. Only group results are written. A screening signal, not a diagnosis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

from pupilad.adni.loaders import (
    ADNI_RAW,
    load_birth_dates,
    load_diagnosis_visits,
    load_fujirebio_ptau217,
    read_adni_table,
)
from pupilad.evaluation import (
    auc_with_ci,
    cross_validated_scores,
    locked_split,
    logistic_model,
    metrics_at_threshold,
    paired_auc_difference,
    threshold_for_sensitivity,
)
from pupilad.paths import RESULTS_DIR

SCREEN_RESULTS = RESULTS_DIR / "battery_screen"
DIAGNOSIS_WINDOW_DAYS = 90
TAU_WINDOW_DAYS = 365
TARGET_AUC = 0.85
MIN_BOOSTING_GAIN = 0.01
LEARNING = [f"AVTOT{i}" for i in range(1, 6)]
SCORES = ["CATANIMSC", *LEARNING, "AVDEL30MIN"]
SPAN = ["DSPANFOR", "DSPANBAC"]
EXTRA = ["AVTOT6", "AVDELTOT", "TRAASCOR", "TRABSCOR"]
DEMOGRAPHICS = ["age", "female", "education"]
MODELS = {
    "demographics": DEMOGRAPHICS,
    "current_battery": [*DEMOGRAPHICS, "animals"],
    "upgraded_battery": [*DEMOGRAPHICS, "animals", "words_learned", "words_recalled"],
}
MODELS["extended_battery"] = [
    *MODELS["upgraded_battery"],
    "words_after_second_list",
    "words_recognised",
    "trails_a_s",
    "trails_b_s",
    "trails_b_missing",
]
MAIN_MODEL, MAIN_CONTRAST = "upgraded_battery", "impaired_vs_normal"
CONTRASTS = {
    "impaired_vs_normal": ("MCI", "Dementia"),
    "mci_vs_normal": ("MCI",),
    "dementia_vs_normal": ("Dementia",),
}


def load_people(adni_dir=ADNI_RAW):
    """One row per person: first visit with every score, a diagnosis and demographics."""
    table = read_adni_table("NEUROBAT.csv", ["RID", "VISDATE", *SCORES, *SPAN, *EXTRA], adni_dir)
    for column in (*SCORES, *SPAN, *EXTRA):
        values = pd.to_numeric(table[column], errors="coerce")
        table[column] = values.where(values >= 0)
    table["date"] = pd.to_datetime(table["VISDATE"], errors="coerce")
    table = table.dropna(subset=["date", *SCORES])
    visits = load_diagnosis_visits(adni_dir).rename(columns={"date": "dx_date"})
    table = table.merge(visits, on="RID")
    table["gap"] = (table["dx_date"] - table["date"]).dt.days.abs()
    table = table[table["gap"] <= DIAGNOSIS_WINDOW_DAYS]
    table = table.sort_values(["RID", "date", "gap"]).groupby("RID").head(1).set_index("RID")
    demographics = read_adni_table("PTDEMOG.csv", ["RID", "PTGENDER", "PTEDUCAT"], adni_dir)
    demographics = demographics.dropna().groupby("RID").first()
    sex = demographics["PTGENDER"].astype(str).str.strip()
    sex = sex.map({"Female": 1, "2": 1, "2.0": 1, "Male": 0, "1": 0, "1.0": 0})
    birth = load_birth_dates(adni_dir)
    people = pd.DataFrame(
        {
            "date": table["date"],
            "diagnosis": table["value"],
            "age": (table["date"] - birth.reindex(table.index)).dt.days / 365.25,
            "female": sex.reindex(table.index),
            "education": pd.to_numeric(demographics["PTEDUCAT"]).reindex(table.index),
            "animals": table["CATANIMSC"],
            "words_learned": table[LEARNING].sum(axis=1),
            "words_recalled": table["AVDEL30MIN"],
            "span_forward": table["DSPANFOR"],
            "span_backward": table["DSPANBAC"],
            "words_after_second_list": table["AVTOT6"],
            "words_recognised": table["AVDELTOT"],
            "trails_a_s": table["TRAASCOR"],
            "trails_b_s": table["TRABSCOR"],
            "trails_b_missing": table["TRABSCOR"].isna().astype(float),
        }
    )
    return people.dropna(subset=[*DEMOGRAPHICS, "diagnosis"]).sort_index()


def split(people):
    development, test = locked_split(people.index.to_numpy(), people["diagnosis"].to_numpy())
    return people.loc[development], people.loc[test]


def contrast(people, name):
    patients = CONTRASTS[name]
    chosen = people[people["diagnosis"].isin(["CN", *patients])]
    return chosen, chosen["diagnosis"].isin(patients).astype(int).to_numpy()


def at_cutoff(y, scores, cutoff):
    flagged = np.asarray(scores) >= cutoff
    sensitivity, specificity = flagged[y == 1].mean(), (~flagged[y == 0]).mean()
    return {
        "accuracy": float(np.mean(flagged == y)),
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        **metrics_at_threshold(y, scores, cutoff),
    }


def balanced_cutoff(y, scores):
    """Cut-off with the best balanced accuracy."""
    options = np.unique(scores)
    flagged = np.asarray(scores)[:, None] >= options
    balanced = flagged[y == 1].mean(axis=0) + (~flagged[y == 0]).mean(axis=0)
    return float(options[np.argmax(balanced)])


def out_of_fold(people, columns, y, model=None):
    X = people[columns].to_numpy(float)
    return cross_validated_scores(model or logistic_model(), X, y, people.index.to_numpy())


def develop(development):
    """Cross-validated results on the 80%. Returns results and the cut-offs to carry forward."""
    out, cutoffs = {}, {}
    for name in CONTRASTS:
        chosen, y = contrast(development, name)
        out[name] = {"patients": int(y.sum()), "normal": int((y == 0).sum()), "models": {}}
        for model, columns in MODELS.items():
            scores = out_of_fold(chosen, columns, y)
            cutoffs[name, model] = {
                "at_85_sensitivity": threshold_for_sensitivity(y, scores),
                "at_best_balance": balanced_cutoff(y, scores),
            }
            out[name]["models"][model] = {
                **auc_with_ci(y, scores),
                **{k: at_cutoff(y, scores, c) for k, c in cutoffs[name, model].items()},
            }
    chosen, y = contrast(development, MAIN_CONTRAST)
    columns = MODELS[MAIN_MODEL]
    logistic = out_of_fold(chosen, columns, y)
    boosting = out_of_fold(chosen, columns, y, HistGradientBoostingClassifier(random_state=0))
    groups = chosen.index.to_numpy()
    gain = paired_auc_difference(y, boosting, logistic, groups)
    out["boosting_minus_logistic"] = {**gain, "used": gain["difference"] >= MIN_BOOSTING_GAIN}
    with_span = development.dropna(subset=["span_forward", "span_backward"])
    chosen, y = contrast(with_span, MAIN_CONTRAST)
    base = MODELS["current_battery"]
    out["digit_span_added_to_current_battery"] = {
        "people": len(chosen),
        "without": auc_with_ci(y, out_of_fold(chosen, base, y)),
        "with": auc_with_ci(y, out_of_fold(chosen, [*base, "span_forward", "span_backward"], y)),
    }
    return out, cutoffs


def tau_correlation(people, scores, adni_dir):
    draws = load_fujirebio_ptau217(adni_dir).set_index("RID")
    joined = people[["date"]].assign(score=scores).join(draws, rsuffix="_draw", how="inner")
    close = (joined["date_draw"] - joined["date"]).dt.days.abs() <= TAU_WINDOW_DAYS
    joined = joined[close]
    if len(joined) < 20:
        return {"people": len(joined), "spearman_rho": None}
    rho, p = stats.spearmanr(joined["score"], joined["ptau217"])
    return {"people": len(joined), "spearman_rho": float(rho), "p": float(p)}


def locked_test(development, test, cutoffs, boosting, adni_dir):
    out = {}
    for name in CONTRASTS:
        train, y_train = contrast(development, name)
        chosen, y = contrast(test, name)
        out[name] = {"patients": int(y.sum()), "normal": int((y == 0).sum()), "models": {}}
        for model, columns in MODELS.items():
            use_boosting = boosting and model == MAIN_MODEL
            fitted = (
                HistGradientBoostingClassifier(random_state=0) if use_boosting else logistic_model()
            ).fit(train[columns].to_numpy(float), y_train)
            scores = fitted.predict_proba(chosen[columns].to_numpy(float))[:, 1]
            out[name]["models"][model] = {
                **auc_with_ci(y, scores),
                **{k: at_cutoff(y, scores, c) for k, c in cutoffs[name, model].items()},
            }
            if (name, model) == (MAIN_CONTRAST, MAIN_MODEL):
                out["tau"] = tau_correlation(chosen, scores, adni_dir)
    auc = out[MAIN_CONTRAST]["models"][MAIN_MODEL]["auc"]
    out["main_test"] = {"target": TARGET_AUC, "auc": auc, "met": bool(auc >= TARGET_AUC)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad battery-screen")
    parser.add_argument("--adni-dir", type=Path, default=ADNI_RAW)
    parser.add_argument("--out", type=Path, default=SCREEN_RESULTS)
    parser.add_argument("--run-test", action="store_true", help="score the locked people (once)")
    args = parser.parse_args(argv)
    people = load_people(args.adni_dir)
    development, test = split(people)
    result = {
        "label": "real ADNI people; task scores only, no pupil data",
        "people": people["diagnosis"].value_counts().to_dict(),
        "development_people": len(development),
        "locked_people": len(test),
    }
    result["development"], cutoffs = develop(development)
    if args.run_test:
        path = args.out / "locked_test.json"
        if path.exists():
            raise SystemExit("The locked people were already scored. See locked_test.json.")
        boosting = result["development"]["boosting_minus_logistic"]["used"]
        locked = locked_test(development, test, cutoffs, boosting, args.adni_dir)
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(locked, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    (args.out / "development.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
