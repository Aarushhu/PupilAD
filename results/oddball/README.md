# Oddball replication (rubric row 1)

Dataset: Kim, Morales, Senior & Mather, auditory oddball with pupillometry (OSF
[xbcr5](https://osf.io/xbcr5/); preprint doi:10.1101/2025.10.02.680040). 68 young and 66 older
adults, EyeLink 1000 Plus at 1000 Hz, right eye. Each run has 120 tones: 70% standard
(500 Hz), 15% target (1000 Hz) and 15% distractor (white noise). There are passive and active
runs, each without and with threat of shock. For older adults only the pre session is used,
which is the paper's sample.

## How to rerun

```
pupilad oddball-preprocess --raw-dir <archive folder> --derived-dir <local folder>   # ~90 min
pupilad oddball-replicate  --derived-dir <local folder>
```

Per-tone and per-person tables stay in the local derived folder. Only
`row1_oddball_replication.json` is committed.

## What the files contain (checked)

- The stimulus type in each behaviour file matches the EDF stimulus codes in 100% of tones.
- An onset marker follows each code by about 59 ms. In active runs, the response marker minus
  the onset marker equals the logged reaction time exactly.
- One young adult (sub-10) has no behaviour files. Their stimulus types come from the EDF codes.
- 1,066 runs were read, with 127,849 tones. 80.5% of tones were kept: the baseline is at least
  half valid, the 2 s window is at least half valid, and there is no shock in the window.

## Measure

The peak change within 2 s of tone onset, as percent of the 500 ms pre-tone baseline,
following the paper's Methods. The cleaning is the project's shared pipeline: blinks widened
by 100 ms, gaps filled up to 0.5 s, 4 Hz low-pass. EyeLink pupil size is in tracker units,
not mm, so percent change is the main measure.

## Results

Tests are simple per-person analogs of the paper's mixed ANOVAs: paired t-tests within
people and Welch t-tests between age groups. People are included if at least half their tones
were kept and every tone type has at least 5 (65 young and 64 older adults; the paper used
63 and 63).

| Effect | Ours | Paper | Checked for row 1 |
|---|---|---|---|
| Active: rare tones > standard | type 2: +2.0%, d_z 0.95; type 3: +1.2%, d_z 0.64; both p < .001 | stimulus F(2,248) = 38.6, p < .001 | ✅ |
| Passive: threat > no threat | +0.45%, d_z 0.20, p = .027 | F(1,122) = 4.41, p = .038 | ✅ |
| Active: young > older on the standard | +1.3%, d = 0.49, p = .009 | p < .035 | ✅ |
| Active: young > older on the rare tones | type 2 p = .22, type 3 p = .19 | distractor p < .035, target p = .119 | partly |
| Active: age, all tones together | p = .10 | F(1,124) = 6.10, p = .015 | not replicated |
| Active: threat on the standard | p = .21 | F(1,124) = 10.05, p = .002 | not replicated |
| Passive: rare tones vs standard | type 3: +1.3%, p < .001; type 2: p = .65 | stimulus F(2,244) = 2.59, p = .084 | differs |

**Row 1 (oddball) is met:** the three effects chosen in advance all replicate. Two
secondary effects do not, and the passive stimulus effect differs. The tests and the
inclusion rule are not the paper's ANOVA, so some difference is expected.

## Which rare tone is the target?

The files don't say. The data point clearly to **type 2 = target (1000 Hz)** and
**type 3 = distractor (white noise)**:
- Being task-relevant (active minus passive, relative to the standard) raises the response to
  type 2 by 1.9% (d_z 0.80, p < .001), and to type 3 not at all (p = .58).
- Type 3 dilates the pupil even when people are told to ignore the tones, as a loud noise burst
  would.

This is an inference, so it should be confirmed with the authors before the poster names
them.

## Row 6 on a second task: simulated Alzheimer's profile

`pupilad oddball-simulated-ad` plants the David et al. (2025) change into the real older-adult
recordings: smaller oddball responses, d = 0.46. It then checks whether it can be detected.
- 56 older adults, and each draw labels a random half "patients".
- Each of their tone responses is lowered by d × the between-person SD of that response.
- Detection uses logistic regression on each person's 6 mean responses (passive and active ×
  3 tones), with the shared evaluation (locked split, grouped 5-fold CV).
- 50 draws per scale. Per-draw AUCs are in `row6_simulated_ad_runs.csv`.

| Planted change | Drop in active only, 6 responses | Drop in all tones (conservative) | Active target response alone |
|---|---|---|---|
| none | 0.48 | 0.48 | 0.41 |
| published (d = 0.46) | 0.70 (5–95%: 0.46–0.84) | 0.67 (0.35–0.82) | 0.61 |
| × 2 | 0.84 | 0.83 | 0.75 |
| × 3 | 0.91 | 0.89 | 0.85 |
| × 4 | 0.95 | 0.92 | 0.92 |

Values are median AUC over 50 draws.

- **Not met at the published size** (target 0.85). It is reached at about 2–3 times the
  published change, as on digit span. The oddball does better than digit span at the
  published size (0.67–0.70 vs 0.56–0.65), because the change shows up in 6 related responses.
  That assumes AD lowers every tone's response by the same d.
- The "drop in active only" column lets the untouched passive responses act as each person's
  own reference. The conservative column removes that advantage. It was added after the first
  run (logged in `results/redesign_log.md`).
- With no change planted, the single-feature AUC sits below 0.5 (0.41). This is the known
  small-sample effect of cross-validation on a feature with no signal (see row 5), not a
  learned pattern.
- Caveats: 56 people is small, so single draws vary widely. The controls are healthy
  60-year-olds, not the 70-year-olds of a clinic. One published group effect (p = .06) sets
  the planted size.
