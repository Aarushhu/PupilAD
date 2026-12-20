# ds003838 methods

All parameters were set before the group results were looked at, and match the phase-1 run of
12 Oct 2026, except the baseline (see the note below). They live as named constants in `src/pupilad/ds003838/preprocess.py` and
`src/pupilad/ds003838/features.py`.

> **Baseline changed on 19 Dec 2026 from 0.5 s to 5 s**, to match the ELN plan. The change was made
> after the 0.5 s group results had been seen, but before any 5 s group results existed. Both
> versions are saved: 5 s in `results/ds003838/` and `results/lcei/`, and 0.5 s in
> `results/baseline_0p5s/`. Report both in the redesign log.

### What the baseline change did

Both versions were run on 20 Dec 2026 from the same raw data. The 0.5 s run matched the results
saved earlier, apart from rounding. p values are Holm-corrected.

| | 0.5 s | 5 s |
|---|---|---|
| People who pass quality control | 42 of 84 | 39 of 84 |
| Trials kept | 5,373 | 5,054 |
| Memory minus control, 5 digits (mm) | 0.214 | 0.210 |
| Memory minus control, 9 digits (mm) | 0.359 | 0.364 |
| Memory minus control, 13 digits (mm) | 0.232 | 0.270 |
| 13 minus 9 digits, last digit (mm) | −0.128, p = 0.015 | −0.093, p = 0.038 |
| 13 minus 5 digits, whole-sequence average (mm) | +0.056, p = 0.089 | +0.101, p = 0.004 |
| Reliability of 9-digit end dilation (Spearman–Brown) | 0.72 | 0.81 |
| LCEI above the 95th percentile (5% expected) | 5 of 42 (12%) | 3 of 39 (8%) |

- sub-033, sub-065 and sub-082 no longer pass. The longer epoch includes more invalid samples, so
  they have fewer than 27 control trials left, and sub-033 also has fewer than 54 memory trials.
  The quality limits were not changed.
- The main effect and the inverted U hold in both versions.
- The whole-sequence 13 minus 5 difference is significant only with 5 s. Because the baseline was
  changed after the first results were seen, do not present it as a confirmed finding.

## Data

- OpenNeuro ds003838 v1.0.6. 86 participants, 84 with pupil data (sub-017 and sub-094 have none).
- Pupil Labs Core, 120 Hz, `diameter_3d` (mm) from the `3d c++` model, both eyes.
- Task: auditory digit span, digits every 2 s. Memory condition (memorize, then recall) and
  control condition (just listen) at 5, 9 and 13 digits. 162 sequences per person
  (108 memory, 54 control) in 9 blocks of 18.
- NASA-TLX was given three times, after blocks 3, 6 and 9. Each administration covers a mix of all
  three loads, so TLX cannot be matched to a specific load.

## Preprocessing (per eye)

1. Mark samples invalid if confidence < 0.6, blink flag = 1, or diameter outside 1.5–9 mm.
2. Extend every invalid stretch by 100 ms on each side.
3. Resample valid samples onto a uniform 120 Hz grid with linear interpolation; gaps longer than
   500 ms stay missing.
4. Zero-phase 4th-order Butterworth low-pass at 4 Hz, then keep every 6th sample (20 Hz).
5. Use the dominant eye unless the other eye has at least 15 percentage points more valid data.

## Epochs and features

- One epoch per digit sequence, from 5 s before the first digit to 2 s after the last.
- Baseline = mean of the 5 s before the first digit; all values are change from baseline (mm).
- Per-digit value = mean in each 2 s window after each digit onset.
- End-of-sequence value = the window of the last digit.
- A trial is rejected if more than 30% of its samples were originally invalid or the sequence is
  incomplete. A person is excluded if fewer than 54 memory or 27 control trials survive.

Per-person features (`subject_features.csv`):

| Feature | Definition |
|---|---|
| `mem_minus_ctrl_end_{5,9,13}` | memory minus control end-of-sequence dilation |
| `mem_minus_ctrl_sequence_mean_{L}` | memory minus control, averaged over all digit windows |
| `load_slope_end_mm_per_digit` | least-squares slope of `mem_minus_ctrl_end` over load 5, 9, 13 |
| `load_quadratic_contrast_end` | 5-digit − 2 × 9-digit + 13-digit effect; negative means inverted U |
| `sequence_slope_mem_minus_ctrl_{L}` | within-sequence slope over digits 1…L, memory minus control |
| `encoding_slope_memory` | slope over digits 1–5, all memory trials pooled |
| `slope_digits_1to7_load13`, `slope_digits_8to13_load13` | 13-digit memory slopes before and after typical capacity |
| `tlx_{mental,effort,raw}_{1,2,3,mean}` | NASA-TLX mental demand, effort, and mean of all six scales |

### The 12 pupil features

`pupilad pupil-features` writes `pupil_features_by_trial.csv` (11 features for each kept trial)
and `pupil_features_by_person.csv` (all 12 for each person and condition). The code is in
`src/pupilad/pupil_features.py`. The task window runs from the first digit to 2 s after the onset
of the last digit. The recovery window is the 2 s after that.

| Feature | Definition |
|---|---|
| `baseline_mm` | mean diameter in the 5 s before the first digit |
| `peak_dilation_mm` | highest dilation in the task window |
| `latency_to_peak_s` | time from the first digit to the peak |
| `recovery_slope_mm_s` | straight-line slope of dilation in the recovery window |
| `load_slope_mm` | slope of end-of-sequence dilation over 5, 9 and 13 digits, in mm per digit |
| `cv` | SD / mean of diameter in the task window |
| `auc_mm_s` | mean dilation × length of the task window |
| `drift_mm_s` | straight-line slope of dilation over the task window |
| `rise_time_s` | time from 10% to 90% of the peak |
| `trough_mm` | lowest dilation in the task window |
| `asymmetry` | mean of (left − right) / average of the two eyes |
| `valid_ratio` | share of samples in the epoch that were originally valid |

A window with fewer than half its samples valid gives a missing value, not 0. Memory minus control
`load_slope_mm` should equal `load_slope_end_mm_per_digit` above, which checks one against the
other. AUC, latency, rise time and trough depend on sequence length, so compare them only between
conditions at the same load. `valid_ratio` measures recording quality, not effort.

## Statistics

- Paired effects: mean with 95% bootstrap CI (10,000 resamples, seed 2027), Cohen's dz with
  bootstrap CI, rank-biserial correlation and Wilcoxon signed-rank p.
- Correlations: Spearman ρ with bootstrap CI.
- Within-person TLX test: repeated-measures correlation across the three TLX administrations
  (CI from a Fisher-z approximation).
- Holm correction within each family of tests.
