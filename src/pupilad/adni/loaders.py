import pandas as pd

from pupilad.paths import ADNI_RAW

MATCH_WINDOW_DAYS = 90

COGNITIVE_SCORES = {
    "MMSE": ("MMSE.csv", "MMSCORE", "MMSE (0-30)", "lower"),
    "MoCA": ("MOCA.csv", "MOCA", "MoCA (0-30)", "lower"),
    "ADAS13": ("ADAS.csv", "TOTAL13", "ADAS-Cog13 (0-85)", "higher"),
    "CDRSB": ("CDR.csv", "CDRSB", "CDR sum of boxes (0-18)", "higher"),
    "LM_delayed": ("NEUROBAT.csv", "LDELTOTAL", "Logical Memory delayed (0-25)", "lower"),
    "TrailsB": ("NEUROBAT.csv", "TRABSCOR", "Trails B time (s)", "higher"),
    "DigitSpan_forward": ("NEUROBAT.csv", "DSPANFOR", "Digit span forward (0-12)", "lower"),
    "DigitSpan_backward": ("NEUROBAT.csv", "DSPANBAC", "Digit span backward (0-12)", "lower"),
}

C2N_EXCLUDED_FLAGS = ("LOD", "Contaminant present p-tau", "QNS")


def read_adni_table(filename, columns, adni_dir=ADNI_RAW):
    return pd.read_csv(adni_dir / filename, usecols=columns, low_memory=False)


def first_draw_per_participant(table, value_column):
    table = table.assign(date=pd.to_datetime(table["EXAMDATE"], errors="coerce"))
    table = table.dropna(subset=["date", value_column])
    table = table[table[value_column] > 0]
    return (
        table.sort_values(["RID", "date"])
        .groupby("RID", as_index=False)
        .head(1)[["RID", "date", value_column]]
        .reset_index(drop=True)
    )


def load_fujirebio_ptau217(adni_dir=ADNI_RAW):
    table = read_adni_table(
        "UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv", ["RID", "EXAMDATE", "pT217_F"], adni_dir
    )
    return first_draw_per_participant(table, "pT217_F").rename(columns={"pT217_F": "ptau217"})


def load_c2n_ptau217_ratio(adni_dir=ADNI_RAW):
    table = read_adni_table(
        "C2N_PRECIVITYAD2_PLASMA.csv", ["RID", "EXAMDATE", "pT217_npT217_C2N", "Comments"], adni_dir
    )
    flagged = table["Comments"].fillna("").str.contains("|".join(C2N_EXCLUDED_FLAGS), case=False)
    table = table[~flagged]
    return first_draw_per_participant(table, "pT217_npT217_C2N").rename(
        columns={"pT217_npT217_C2N": "ptau217"}
    )


def load_score_visits(filename, column, adni_dir=ADNI_RAW):
    table = read_adni_table(filename, ["RID", "VISDATE", column], adni_dir)
    table = table.assign(
        date=pd.to_datetime(table["VISDATE"], errors="coerce"),
        value=pd.to_numeric(table[column], errors="coerce"),
    )
    return table[table["value"] >= 0].dropna(subset=["date"])[["RID", "date", "value"]]


def load_diagnosis_visits(adni_dir=ADNI_RAW):
    table = read_adni_table("DXSUM.csv", ["RID", "EXAMDATE", "DIAGNOSIS"], adni_dir)
    table = table.assign(date=pd.to_datetime(table["EXAMDATE"], errors="coerce"))
    return table.dropna(subset=["date", "DIAGNOSIS"]).rename(columns={"DIAGNOSIS": "value"})[
        ["RID", "date", "value"]
    ]


def load_birth_dates(adni_dir=ADNI_RAW):
    table = read_adni_table("PTDEMOG.csv", ["RID", "PTDOB"], adni_dir).dropna()
    table = table.assign(
        birth_date=pd.to_datetime("15/" + table["PTDOB"], format="%d/%m/%Y", errors="coerce")
    )
    return table.dropna(subset=["birth_date"]).groupby("RID")["birth_date"].first()


def nearest_visit(anchors, visits, window_days=MATCH_WINDOW_DAYS):
    merged = anchors[["RID", "date"]].merge(visits, on="RID", suffixes=("", "_visit"))
    merged["gap_days"] = (merged["date_visit"] - merged["date"]).dt.days.abs()
    merged = merged[merged["gap_days"] <= window_days]
    nearest = merged.sort_values(["RID", "gap_days"]).groupby("RID").head(1)
    return nearest.set_index("RID")["value"]


def build_matched_table(anchors, adni_dir=ADNI_RAW, window_days=MATCH_WINDOW_DAYS):
    table = anchors.set_index("RID").copy()
    loaded = {}
    for score, (filename, column, _, _) in COGNITIVE_SCORES.items():
        key = (filename, column)
        if key not in loaded:
            loaded[key] = load_score_visits(filename, column, adni_dir)
        table[score] = nearest_visit(anchors, loaded[key], window_days)
    table["diagnosis"] = nearest_visit(anchors, load_diagnosis_visits(adni_dir), window_days)
    birth_dates = load_birth_dates(adni_dir)
    table["age"] = (table["date"] - birth_dates.reindex(table.index)).dt.days / 365.25
    return table
