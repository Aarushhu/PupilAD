"""Read the EyeLink recordings and behaviour files of the auditory oddball study (OSF xbcr5).

Source: Kim, Morales, Senior & Mather, bioRxiv doi:10.1101/2025.10.02.680040 (v1, Oct 2025).
120 tones a run: 70% standard (500 Hz), 15% target (1000 Hz), 15% distractor (white-noise
burst), ISI 2.2/2.3/2.4 s. Passive runs: ignore the tones. Active runs: one button for the
target, another for all other tones. Each is run without and with threat of shock.
EyeLink 1000 Plus, 1000 Hz, right eye, pupil diameter in tracker units (no mm calibration).

What the files say (checked on several runs, see results/oddball/README.md):
- Behaviour `.xls`, no header: column 1 stimulus type (1 standard, 2 and 3 the two rare
  tones), column 2 ISI (s); active runs add accuracy (column 4) and RT in s (column 5).
- EDF messages per trial: TRIALID, a stimulus code, then an onset marker ~59 ms later, then
  in active runs a response marker. The codes differ by run type (active 113-115 / 116 / 117,
  passive 106-108 / 109, passive threat 125-127 / 128, active threat 132-134 / 135 / 136);
  the response marker minus the onset marker equals the logged RT. 666 marks a shock.
- The paper doesn't say which of types 2 and 3 is the target, so they stay "rare_2" and
  "rare_3" until that is confirmed.

Older adults have a pre and a post session (an intervention trial); the paper's sample is the
pre session, so only `ses-pre` is used.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {"young": Path("YoungAdults"), "older": Path("OlderAdults")}
SESSION = "ses-pre"
TASKS = {
    "active": ("active", False),
    "activeshock": ("active", True),
    "activeS": ("active", True),
    "passive": ("passive", False),
    "passiveshock": ("passive", True),
    "passiveS": ("passive", True),
}
STIMULI = {1: "standard", 2: "rare_2", 3: "rare_3"}
SHOCK_CODE = "666"
NAME = re.compile(r"(sub-[^_]+)_(?:(ses-[a-z]+)_)?task-([A-Za-z]+)_run-(\d+)_eyetrack\.edf$")


def recordings(raw_dir):
    """Every usable oddball run: group, subject, task, threat, run, EDF path and behaviour path."""
    rows = []
    for group, folder in GROUPS.items():
        eye_dir = Path(raw_dir) / folder / "EyeData"
        beh_dir = Path(raw_dir) / folder / "BehvData"
        if group == "older":
            eye_dir, beh_dir = eye_dir / SESSION, beh_dir / SESSION
        for path in sorted(eye_dir.glob("*_eyetrack.edf")):
            match = NAME.match(path.name)
            if not match or match.group(3) not in TASKS:
                continue  # resting-state runs
            subject, _, task_name, run = match.groups()
            task, threat = TASKS[task_name]
            behaviour = beh_dir / path.name.replace("_eyetrack.edf", "_beh.xls")
            rows.append(
                {
                    "group": group,
                    "subject": subject,
                    "task": task,
                    "threat": threat,
                    "run": int(run),
                    "edf": str(path),
                    "behaviour": str(behaviour) if behaviour.exists() else None,
                }
            )
    return pd.DataFrame(rows)


def read_behaviour(path):
    import xlrd  # only needed for the oddball data

    sheet = xlrd.open_workbook(path).sheet_by_index(0)
    rows = []
    for index in range(sheet.nrows):
        values = sheet.row_values(index)
        rows.append(
            {
                "stim_type": int(values[0]),
                "isi_s": float(values[1]),
                "correct": float(values[3]) if len(values) > 4 and values[3] != "" else np.nan,
                "rt_s": float(values[4]) if len(values) > 4 and values[4] != "" else np.nan,
            }
        )
    return pd.DataFrame(rows)


def trial_events(messages):
    """Per-trial stimulus code, onset time and response time from EDF messages.

    `messages` is a list of (time_s, text). A trial runs from one TRIALID to the next. The
    first numeric message after TRIALID is the stimulus code, the next is the onset marker,
    and a third (active runs only) is the response marker.
    """
    trials, current = [], None
    shocks = []
    for time, text in messages:
        text = text.strip()
        if text.startswith("TRIALID"):
            current = {"trial": len(trials) + 1, "codes": [], "times": []}
            trials.append(current)
        elif text == SHOCK_CODE:
            shocks.append(time)
        elif current is not None and text.isdigit():
            current["codes"].append(int(text))
            current["times"].append(time)
    rows = []
    for trial in trials:
        codes, times = trial["codes"], trial["times"]
        rows.append(
            {
                "trial": trial["trial"],
                "code": codes[0] if codes else np.nan,
                "onset_s": times[1] if len(times) > 1 else (times[0] if times else np.nan),
                "response_s": times[2] if len(times) > 2 else np.nan,
            }
        )
    return pd.DataFrame(rows), np.asarray(shocks, dtype=float)


def code_types(codes):
    """Stimulus type from codes alone: the most common code is standard (1), then by value."""
    values, counts = np.unique(codes[np.isfinite(codes)], return_counts=True)
    standard = values[np.argmax(counts)]
    rare = sorted(v for v in values if v != standard)
    mapping = {standard: 1, **{v: i + 2 for i, v in enumerate(rare)}}
    return np.array([mapping.get(c, 0) for c in codes])


def read_edf(path):
    import eyelinkio  # only needed for the oddball data

    edf = eyelinkio.read_edf(str(path))
    fields = list(edf["info"]["sample_fields"])
    pupil = np.asarray(edf["samples"][fields.index("ps")], dtype=float)
    times = np.asarray(edf["times"], dtype=float)
    blinks = np.asarray([(start, end) for _, start, end in edf["discrete"]["blinks"]], dtype=float)
    messages = [
        (float(time), text.decode(errors="replace"))
        for time, text in edf["discrete"]["messages"]
        if not text.startswith(b"!CAL")
    ]
    return times, pupil, blinks.reshape(-1, 2), messages, float(edf["info"]["sfreq"])


def blink_mask(times, blinks):
    mask = np.zeros(len(times), dtype=bool)
    for start, end in blinks:
        mask[np.searchsorted(times, start) : np.searchsorted(times, end, side="right")] = True
    return mask
