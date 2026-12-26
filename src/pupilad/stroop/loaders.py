"""Read the EyeLink sample reports of the Ziaka & Protopapas Stroop study (OSF fxgkd).

Source: Ziaka, L. & Protopapas, A. Pupillometry, gaze and behavioural measures in single-item
and multi-item Stroop tasks (accepted manuscript and R scripts on OSF, https://osf.io/fxgkd/).
EyeLink 1000 Plus, 1000 Hz, one eye.

The sample reports are tab-separated with "." for missing values and comma decimals. Each file
holds one task and one condition. File names follow the authors' `Preprocessing_Pupil.R`:

    task  SNI single item, DTB dense top-to-bottom, STB sparse top-to-bottom, SLR sparse
          left-to-right
    cond  INC incongruent, CTR neutral (a row of Xs), SCANINC / SCANCTR the letter-scanning
          baselines recorded before each condition to correct for eye position

`INC_Cl_SR2.txt` (DTB incongruent) is read by the authors' script but is not in the OSF
archive, so DTB can't be rebuilt from raw samples. Their final table `all.txt` has it.
The `condition` column inside some files is wrong (the STB neutral file says INC), so the
condition comes from the file name, as in the authors' script.
"""

from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("SNI", "DTB", "STB", "SLR")
CONDITIONS = ("INC", "CTR", "SCANINC", "SCANCTR")
FILES = {
    ("SNI", "CTR"): "CTR_SI_R1.txt",
    ("SNI", "SCANCTR"): "SCANCTR_SI_R1.txt",
    ("SNI", "INC"): "INC_SI_SR1.txt",
    ("SNI", "SCANINC"): "SCANINC_SI_R1.txt",
    ("DTB", "CTR"): "CTR_Cl_SR2.txt",
    ("DTB", "SCANCTR"): "SCANCTR_Cl_SR2.txt",
    ("DTB", "INC"): "INC_Cl_SR2.txt",
    ("DTB", "SCANINC"): "SCANINC_Cl_SR2.txt",
    ("STB", "CTR"): "CTR_CO_SR1.txt",
    ("STB", "SCANCTR"): "SCANCTR_CO_SR1.txt",
    ("STB", "INC"): "INC_CO_SR1.txt",
    ("STB", "SCANINC"): "SCANINC_CO_SR1.txt",
    ("SLR", "CTR"): "CTR_K_SR1.txt",
    ("SLR", "SCANCTR"): "SCANCTR_K_SR1.txt",
    ("SLR", "INC"): "INC_K_SR1.txt",
    ("SLR", "SCANINC"): "SCANINC_K_SR1.txt",
}
SAMPLE_DIR = Path("DataAnalysis") / "Preprocessing Scripts" / "Pupil size Preprocessing"
AUTHORS_TABLE = Path("DataAnalysis") / "Main Analysis" / "all.txt"

SAMPLE_RATE_HZ = 1000.0
# Tracker units to mm from the authors' artificial-pupil recording: a 6 mm pupil read 8774.889
# units (Preprocessing_Pupil.R; manuscript, "Pupil Size and Dwell Time Measures").
UNITS_PER_6_MM = 8774.889
MM_PER_UNIT = 6.0 / UNITS_PER_6_MM

# Exclusions from the manuscript ("Two participants were excluded from all tasks due to poor
# calibration. Three additional participants were excluded from the DTB task only") with the
# labels from Preprocessing_Pupil.R. The script also drops sym60 and sym60a from SNI.
EXCLUDED_ALL = ("sym46", "sym62")
EXCLUDED_BY_TASK = {"DTB": ("sym45", "sym25a"), "SNI": ("sym60", "sym60a")}

COLUMNS = (
    "RECORDING_SESSION_LABEL",
    "TRIAL_INDEX",
    "LEFT_INTEREST_AREA_ID",
    "LEFT_IN_BLINK",
    "LEFT_PUPIL_SIZE",
    "RIGHT_INTEREST_AREA_ID",
    "RIGHT_IN_BLINK",
    "RIGHT_PUPIL_SIZE",
    "IP_START_TIME",
    "TIMESTAMP",
)


def number(column):
    """EyeLink text to float: "." is missing and the decimal mark is a comma."""
    text = column.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(text.where(text != "."), errors="coerce")


def left_else_right(frame, name):
    """The authors take the left-eye column when it has a value, else the right (one eye each)."""
    left = frame[f"LEFT_{name}"]
    return left.where(left != ".", frame[f"RIGHT_{name}"])


def parse_sample_report(frame):
    """Sample report rows to subject, trial, time (s), pupil (mm), blink flag and interest area."""
    pupil_units = number(left_else_right(frame, "PUPIL_SIZE"))
    blink = number(left_else_right(frame, "IN_BLINK"))
    time_ms = number(frame["TIMESTAMP"]) - number(frame["IP_START_TIME"])
    return pd.DataFrame(
        {
            "subject": frame["RECORDING_SESSION_LABEL"].astype(str).to_numpy(),
            "trial": pd.to_numeric(frame["TRIAL_INDEX"]).astype(int).to_numpy(),
            "time_s": (time_ms / 1000.0).to_numpy(dtype=float),
            # Zero is how EyeLink reports a lost pupil, so it counts as missing.
            "pupil_mm": (pupil_units.where(pupil_units > 0) * MM_PER_UNIT).to_numpy(dtype=float),
            "blink": (blink == 1).to_numpy(),
            "ia": number(left_else_right(frame, "INTEREST_AREA_ID")).to_numpy(dtype=float),
        }
    )


def read_sample_report(path):
    frame = pd.read_csv(path, sep="\t", dtype=str, usecols=list(COLUMNS))
    return parse_sample_report(frame)


def cached_samples(raw_dir, derived_dir, task, condition):
    """Parsed samples for one file, cached as parquet (reading the text takes ~15-30 s a file).

    Returns None when the file is missing from the archive.
    """
    source = Path(raw_dir) / SAMPLE_DIR / FILES[(task, condition)]
    cache = Path(derived_dir) / "samples" / f"{task}_{condition}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    if not source.exists():
        return None
    samples = read_sample_report(source)
    cache.parent.mkdir(parents=True, exist_ok=True)
    samples.to_parquet(cache, index=False)
    return samples


def excluded(subject, task):
    return subject in EXCLUDED_ALL or subject in EXCLUDED_BY_TASK.get(task, ())


def block_map(task):
    """Item number (1-60) to block (1-12) of 5 items, exactly as in Preprocessing_Pupil.R.

    Items are numbered column by column, so in the multi-item tasks a block of 5 successive
    items in reading order is every d-th interest area from a starting number b.
    SNI uses the trial number, and successive trials are successive items.
    """
    if task == "STB":
        starts, step = np.repeat(np.arange(1, 7), 2) + np.tile([0, 1], 6) * 30, 6
    elif task == "DTB":
        starts, step = np.repeat(np.arange(1, 4), 4) + np.tile(np.arange(4), 3) * 15, 3
    else:
        starts, step = np.arange(12) * 5 + 1, 1
    mapping = np.zeros(61, dtype=int)
    for block, start in enumerate(starts, start=1):
        mapping[start + np.arange(5) * step] = block
    return mapping


def read_authors_table(raw_dir):
    """The authors' block-level table (`all.txt`), in their units (mm, block means)."""
    table = pd.read_csv(Path(raw_dir) / AUTHORS_TABLE, sep=r"\s+", quotechar='"')
    return table.rename(columns={"IA_5": "block"})
