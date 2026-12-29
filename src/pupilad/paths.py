from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

DS003838_RAW = DATA_DIR / "ds003838" / "raw"
DS003838_SLIM = DATA_DIR / "ds003838" / "slim"
DS003838_DERIVED = DATA_DIR / "ds003838" / "derived"
DS003838_RESULTS = RESULTS_DIR / "ds003838"

ADNI_RAW = DATA_DIR / "adni"
ADNI_DERIVED = DATA_DIR / "adni" / "derived"
ADNI_TAU_RESULTS = RESULTS_DIR / "adni_tau"

STROOP_RAW = DATA_DIR / "stroop" / "raw"
STROOP_DERIVED = DATA_DIR / "stroop" / "derived"
STROOP_RESULTS = RESULTS_DIR / "stroop"

PATIENT_AD_FILE = DATA_DIR / "patient_ad" / "2021-4568.a1.xlsx"
PATIENT_AD_RESULTS = RESULTS_DIR / "patient_pilot_ad"

TAU_PUPIL_RESULTS = RESULTS_DIR / "tau_pupil_sim"
DIRECTED_RESULTS = RESULTS_DIR / "directed_index"

MCI_ODDBALL_RAW = DATA_DIR / "mci_oddball"
MCI_ODDBALL_RESULTS = RESULTS_DIR / "mci_oddball"

COMBINED_RESULTS = RESULTS_DIR / "combined"

ODDBALL_RAW = DATA_DIR / "oddball" / "raw"
ODDBALL_DERIVED = DATA_DIR / "oddball" / "derived"
ODDBALL_RESULTS = RESULTS_DIR / "oddball"
