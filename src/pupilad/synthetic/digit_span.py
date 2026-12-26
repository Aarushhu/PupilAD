"""Computer-generated digit span recordings with a planted effect (ELN rubric row 5).

Every person is made up. The files use the same layout as OpenNeuro ds003838 (Pavlov et al., 2022,
Sci Data 9:325), so the pipeline that analysed the real recordings runs on them unchanged:

    <out>/raw/participants.tsv
    <out>/raw/sub-XXXX/pupil/sub-XXXX_task-memory_events.tsv
    <out>/raw/sub-XXXX/beh/sub-XXXX_task-memory_beh.tsv
    <out>/slim/sub-XXXX.parquet          (t, eye, conf, diam, blink at 120 Hz, both eyes)
    <out>/ground_truth.tsv               (group labels and planted values; the pipeline never reads it)
    <out>/generator_settings.json, <out>/checksums.sha256, <out>/README.md

Planted effect: people in the "planted" group get extra memorize-minus-listen dilation at the
lowest load (5 digits), the "extra effort at low load" pattern of amnestic MCI in Granholm et al.
(2017). Its size is `effect_d` times the between-person SD of that effect in the real data, so
d = 0 means both groups are generated the same way.

Settings marked "ds003838" are group-level values from this project's own 3 s baseline analysis
of the 41 people who passed quality control (results/ds003838/stats.json and the derived tables);
no individual's data is copied. The rest are stated assumptions.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

SAMPLE_RATE_HZ = 120.0  # Pupil Labs Core rate in ds003838 (Pavlov et al., 2022)
LOADS = (5, 9, 13)
DIGIT_SOA_S = 2.0  # Pavlov et al. (2022)
# Trial timeline from Pavlov et al. (2022): "!" cue 0.5 s, then the memorize/listen instruction
# (about 2 s here), a 3 s baseline period, the digits, a 3 s retention interval, recall of
# 7 / 11 / 15 s (memory trials only) and a 5 s inter-trial interval.
CUE_S = 0.5
INSTRUCTION_S = 2.0
BASELINE_PERIOD_S = 3.0
RETENTION_S = 3.0
RECALL_S = {5: 7.0, 9: 11.0, 13: 15.0}
ITI_S = 5.0
BLOCKS = 9  # 9 blocks of 18: 4 memory and 2 control trials per load (Pavlov et al., 2022)
MEMORY_PER_LOAD_PER_BLOCK = 4
CONTROL_PER_LOAD_PER_BLOCK = 2

# ds003838 group values (3 s baseline, 41 people): mean memorize-minus-listen dilation at the last
# digit and its between-person covariance (mm, mm^2).
EFFECT_MEAN_MM = (0.215, 0.368, 0.249)
EFFECT_COV_MM2 = (
    (0.0513, 0.0121, 0.0067),
    (0.0121, 0.0598, 0.0192),
    (0.0067, 0.0192, 0.0678),
)
CONTROL_END_MM = {5: -0.181, 9: -0.266, 13: -0.269}  # ds003838 mean listen-trial change, last digit
BASELINE_MEAN_MM, BASELINE_SD_MM = 4.55, 0.61  # ds003838 between-person baseline diameter
RECALL_SHARE = {5: 0.92, 9: 0.46, 13: 0.28}  # ds003838 mean share of digits recalled

# Noise. The fast AR(1) component sets the trial-to-trial spread: the end-of-sequence value minus
# the baseline mean differs by about sqrt(2) * its SD, so 0.30 mm gives the ds003838 median
# within-cell trial SD of 0.43 mm. Assumptions: tau 2 s (fast fluctuation), slow drift tau 60 s and
# SD 0.4 mm, 0.4 mm decline over the session (fatigue), 0.02 mm sensor noise, 0.15 mm SD between
# the two eyes.
FAST_NOISE_SD_MM, FAST_NOISE_TAU_S = 0.30, 2.0
SLOW_NOISE_SD_MM, SLOW_NOISE_TAU_S = 0.40, 60.0
SESSION_DRIFT_MM = -0.4
SENSOR_NOISE_SD_MM = 0.02
EYE_OFFSET_SD_MM = 0.15
EVOKED_DECAY_TAU_S = 1.5  # return toward baseline after the sequence (assumption)
# Blinks: 15 per minute (typical resting rate, 10-20/min), 100-300 ms each (assumptions).
BLINKS_PER_MIN = 15.0
BLINK_S = (0.10, 0.30)
# Tracking: most people lose 2-10% of samples; a share lose 40-70% (as with the many poorly tracked
# people in ds003838), so quality control has something to exclude. Independent of group.
POOR_TRACKING_SHARE = 0.15
GOOD_LOSS = (0.02, 0.10)
POOR_LOSS = (0.40, 0.70)
LOSS_EPISODE_S = (0.5, 5.0)
SESSION_START = 1.7e9  # arbitrary Unix time
GROUPS = ("healthy", "planted")


@dataclass
class Settings:
    n_per_group: int = 40
    effect_d: float = 0.8
    seed: int = 1
    planted_load: int = LOADS[0]
    generator_version: str = ""
    notes: list = field(default_factory=list)

    @property
    def planted_mm(self):
        sd = float(
            np.sqrt(EFFECT_COV_MM2[LOADS.index(self.planted_load)][LOADS.index(self.planted_load)])
        )
        return self.effect_d * sd


def ar1(n, sd, tau_s, rng):
    """Stationary AR(1) noise sampled at SAMPLE_RATE_HZ with time constant tau_s."""
    phi = np.exp(-1.0 / (tau_s * SAMPLE_RATE_HZ))
    shocks = rng.normal(0, sd * np.sqrt(1 - phi**2), n)
    shocks[0] = rng.normal(0, sd)
    return lfilter([1.0], [1.0, -phi], shocks)


def trial_order(rng):
    trials = []
    for _ in range(BLOCKS):
        block = [("memory", load) for load in LOADS for _ in range(MEMORY_PER_LOAD_PER_BLOCK)]
        block += [("control", load) for load in LOADS for _ in range(CONTROL_PER_LOAD_PER_BLOCK)]
        trials += [block[i] for i in rng.permutation(len(block))]
    return trials


def evoked_course(times, first_digit, load, end_value):
    """Change from baseline: zero before the first digit, a linear rise to `end_value` across the
    digit windows, held through the last window, then an exponential return toward zero."""
    out = np.zeros_like(times)
    seq_end = first_digit + load * DIGIT_SOA_S
    during = (times >= first_digit) & (times < seq_end)
    out[during] = end_value * np.minimum(
        (times[during] - first_digit) / ((load - 1) * DIGIT_SOA_S), 1.0
    )
    after = times >= seq_end
    out[after] = end_value * np.exp(-(times[after] - seq_end) / EVOKED_DECAY_TAU_S)
    return out


def make_person(subject, group, settings, rng):
    effects = rng.multivariate_normal(EFFECT_MEAN_MM, EFFECT_COV_MM2)
    planted = settings.planted_mm if group == "planted" else 0.0
    effects = dict(zip(LOADS, effects))
    effects[settings.planted_load] += planted
    recall_offset = rng.normal(0, 0.5)
    poor = rng.random() < POOR_TRACKING_SHARE
    loss_share = rng.uniform(*(POOR_LOSS if poor else GOOD_LOSS))

    # Timeline and events.
    events, behaviour, segments = [], [], []
    t = 0.0
    for trial_number, (condition, load) in enumerate(trial_order(rng), start=1):
        first_digit = t + CUE_S + INSTRUCTION_S + BASELINE_PERIOD_S
        end = first_digit + load * DIGIT_SOA_S + RETENTION_S
        if condition == "memory":
            p = np.clip(RECALL_SHARE[load] + 0.1 * recall_offset, 0.02, 1.0)
            n_recalled = int(rng.binomial(load, p))
            recalled = [1 if k < n_recalled else 0 for k in range(load)]  # primacy (simplification)
            end += RECALL_S[load]
            sequence = "".join(str(d) for d in rng.integers(0, 10, load))
            behaviour.append(
                {
                    "participant_id": subject,
                    "task": "remember",
                    "condition": load,
                    "trial": trial_number,
                    "sequence": sequence,
                    "response": sequence[:n_recalled],
                    "NCorrect": n_recalled,
                    "partialScore": n_recalled,
                    "triggerCorrect": "".join(map(str, recalled)),
                }
            )
            end_value = CONTROL_END_MM[load] + effects[load]
        else:
            recalled = None
            end_value = CONTROL_END_MM[load]
        for position in range(1, load + 1):
            onset = first_digit + (position - 1) * DIGIT_SOA_S
            if condition == "memory":
                label = int(f"6{position:03d}{load:02d}{recalled[position - 1]}")
            else:
                label = int(f"5{position:03d}{load:02d}")
            events.append((onset, label))
        segments.append((first_digit, load, end_value))
        t = end + ITI_S
    duration = t

    times = np.arange(0, duration, 1 / SAMPLE_RATE_HZ)
    n = len(times)
    signal = rng.normal(BASELINE_MEAN_MM, BASELINE_SD_MM)
    signal = signal + SESSION_DRIFT_MM * times / duration
    signal = (
        signal
        + ar1(n, SLOW_NOISE_SD_MM, SLOW_NOISE_TAU_S, rng)
        + ar1(n, FAST_NOISE_SD_MM, FAST_NOISE_TAU_S, rng)
    )
    for first_digit, load, end_value in segments:
        start, stop = np.searchsorted(times, [first_digit, first_digit + load * DIGIT_SOA_S + 30])
        signal[start:stop] += evoked_course(times[start:stop], first_digit, load, end_value)

    # Blinks and tracking loss (same for both eyes; Pupil Labs reports blinks per recording).
    blink = np.zeros(n, dtype=np.int8)
    for start in rng.integers(0, n, rng.poisson(BLINKS_PER_MIN * duration / 60)):
        blink[start : start + int(rng.uniform(*BLINK_S) * SAMPLE_RATE_HZ)] = 1
    lost = np.zeros(n, dtype=bool)
    n_lost = 0
    while n_lost < loss_share * n:
        start = int(rng.integers(0, n))
        stop = start + int(rng.uniform(*LOSS_EPISODE_S) * SAMPLE_RATE_HZ)
        n_lost += int((~lost[start:stop]).sum())
        lost[start:stop] = True

    frames = []
    for eye, offset_s in ((1, 0.0), (0, 0.5 / SAMPLE_RATE_HZ)):  # 1 = right, 0 = left, interleaved
        diam = signal + rng.normal(0, EYE_OFFSET_SD_MM) + rng.normal(0, SENSOR_NOISE_SD_MM, n)
        conf = np.clip(rng.normal(0.97, 0.02, n), 0, 1)
        conf[blink == 1] = rng.uniform(0.0, 0.3, int(blink.sum()))
        diam[blink == 1] = 0.0
        conf[lost] = rng.uniform(0.0, 0.5, int(lost.sum()))
        diam[lost] = rng.uniform(0.5, 12.0, int(lost.sum()))
        frames.append(
            pd.DataFrame(
                {
                    "t": SESSION_START + times + offset_s,
                    "eye": np.int8(eye),
                    "conf": conf.astype(np.float32),
                    "diam": diam.astype(np.float32),
                    "blink": blink,
                }
            )
        )
    samples = pd.concat(frames).sort_values("t", kind="stable").reset_index(drop=True)
    events = pd.DataFrame(events, columns=["timestamp", "label"])
    events["timestamp"] += SESSION_START
    events.insert(0, "index", np.arange(len(events)))
    truth = {
        "participant_id": subject,
        "group": group,
        "planted_extra_mm_at_load_5": round(planted, 4),
        **{f"true_mem_minus_ctrl_end_{load}": round(float(effects[load]), 4) for load in LOADS},
        "poor_tracking": bool(poor),
        "target_sample_loss": round(float(loss_share), 3),
    }
    return samples, events, pd.DataFrame(behaviour), truth


def participant_row(subject, rng):
    row = {
        "participant_id": subject,
        "age": int(rng.integers(18, 26)),
        "sex": rng.choice(["f", "m"]),
        "hand": "r",
        "eye": "r" if rng.random() < 0.85 else "l",
    }
    # NASA-TLX is random and unrelated to the pupil data: no relationship is planted.
    for administration in (1, 2, 3):
        for scale in ("cog", "phys", "speed", "perf", "effort", "dissap"):
            row[f"NASA_{scale}_{administration}"] = int(rng.integers(3, 21))
    row.update({"EEG_excluded": "no", "ECG_excluded": "no", "pupil_excluded": "no"})
    return row


def generator_fingerprint():
    """SHA-256 of this file (line endings normalized), so a dataset can be matched to its code."""
    text = Path(__file__).read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def write_text_lf(path, text):
    """Write UTF-8 text with LF line endings, so the files are byte-identical on every OS."""
    Path(path).write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def write_tsv(table, path):
    table.to_csv(path, sep="\t", index=False, lineterminator="\n")


def generate(out, settings):
    """Write a complete synthetic cohort to `out`. The same settings always give the same files."""
    out = Path(out)
    settings.generator_version = settings.generator_version or generator_fingerprint()
    rng = np.random.default_rng(settings.seed)
    n = settings.n_per_group * 2
    groups = np.array(GROUPS).repeat(settings.n_per_group)
    groups = groups[rng.permutation(n)]  # group is not visible from the ID
    subjects = [f"sub-S{i:03d}" for i in range(1, n + 1)]
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "slim").mkdir(parents=True, exist_ok=True)
    participants, truth = [], []
    for subject, group in zip(subjects, groups):
        person_rng = np.random.default_rng([settings.seed, int(subject[5:])])
        participants.append(participant_row(subject, person_rng))
        samples, events, behaviour, person_truth = make_person(subject, group, settings, person_rng)
        truth.append(person_truth)
        samples.to_parquet(out / "slim" / f"{subject}.parquet", index=False)
        for kind, table, name in (
            ("pupil", events, "events"),
            ("beh", behaviour, "beh"),
        ):
            folder = out / "raw" / subject / kind
            folder.mkdir(parents=True, exist_ok=True)
            write_tsv(table, folder / f"{subject}_task-memory_{name}.tsv")
    write_tsv(pd.DataFrame(participants), out / "raw" / "participants.tsv")
    write_tsv(pd.DataFrame(truth), out / "ground_truth.tsv")
    settings_dict = {**asdict(settings), "planted_mm": settings.planted_mm}
    write_text_lf(out / "generator_settings.json", json.dumps(settings_dict, indent=2) + "\n")
    write_text_lf(out / "README.md", data_card(settings))
    write_checksums(out)
    return out


DATASET_FILES = ("raw", "slim", "ground_truth.tsv", "generator_settings.json", "README.md")


def write_checksums(out):
    """SHA-256 of every dataset file (not of pipeline outputs written into the folder later)."""
    paths = []
    for name in DATASET_FILES:
        path = out / name
        paths += sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}"
        for p in paths
    ]
    write_text_lf(out / "checksums.sha256", "\n".join(lines) + "\n")


def data_card(settings):
    return f"""# PupilAD synthetic digit span dataset

**Every person in this dataset is computer-generated. No real person's recording is included.**

- Generator: `src/pupilad/synthetic/digit_span.py`, SHA-256 fingerprint `{settings.generator_version}` (first 16 characters, line endings normalized)
- Command: `pupilad synthetic-digitspan --out <folder> --n-per-group {settings.n_per_group} --effect-d {settings.effect_d} --seed {settings.seed}`
- The same command always produces the same files; compare them with `checksums.sha256`.

## Design

- {settings.n_per_group * 2} made-up people, half "healthy" and half "planted", in random order.
- Same layout and trial structure as OpenNeuro ds003838 (Pavlov et al., 2022): 162 digit span
  sequences per person at 5, 9 and 13 digits, 108 memorize and 54 listen, 120 Hz, both eyes.
- **Planted effect:** the "planted" group has {settings.planted_mm:.3f} mm extra memorize-minus-listen
  dilation at 5 digits (Cohen's d = {settings.effect_d}, relative to the between-person SD in
  the real data). Nothing else differs between the groups.
- Realistic noise: slow drift, trial-to-trial fluctuation, blinks, sensor noise, and tracking
  loss, including some poorly tracked people that quality control should exclude.
- Group-level settings (means, spreads, correlations) come from this project's analysis of the
  real ds003838 data; no individual's data is copied.

## Files

| File | Contents |
|---|---|
| `slim/sub-*.parquet` | pupil samples: time, eye, confidence, diameter (mm), blink flag |
| `raw/sub-*/pupil/*_events.tsv` | digit onsets, coded as in ds003838 |
| `raw/sub-*/beh/*_beh.tsv` | recall scores for memorize trials |
| `raw/participants.tsv` | age, sex, dominant eye, NASA-TLX (random, unrelated to the pupil) |
| `ground_truth.tsv` | **the answer key**: group and planted values. The analysis pipeline never reads it; only the final scoring step uses the group column. |
| `generator_settings.json` | the exact settings used |
"""


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad synthetic-digitspan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-per-group", type=int, default=40)
    parser.add_argument("--effect-d", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    settings = Settings(n_per_group=args.n_per_group, effect_d=args.effect_d, seed=args.seed)
    out = generate(args.out, settings)
    print(
        f"Wrote {settings.n_per_group * 2} synthetic people to {out} (planted {settings.planted_mm:.3f} mm)"
    )


if __name__ == "__main__":
    main()
