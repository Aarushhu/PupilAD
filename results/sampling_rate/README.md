# Sampling-rate check: 30 Hz vs 120 Hz (rubric row 9)

Webcams record at about 30 frames per second; ds003838 was recorded at 120 Hz. Do the results
hold at 30 Hz? Target: an AUC drop of 0.05 or less.

## How

- **Same recordings, a quarter of the samples.**
  `pupilad preprocess --input-rate-hz 30` keeps every 4th sample of each eye, which is what a
  30 Hz camera would record.
- **Same pipeline.** Everything after that step is unchanged: cleaning onto the same grid, the
  4 Hz low-pass filter, the 20 Hz output, quality control, features and the LC Effort Index.
- **What this does and doesn't test.** It tests the sampling rate only, not the lower spatial
  precision or lighting problems of a real webcam (Phase 2).
- **Paired comparison:**
  - the same people (the 41 who pass quality control at 120 Hz; all of them also pass at 30 Hz);
  - the same trials (kept at both rates);
  - the same split and folds;
  - for row 6, the same random draws of simulated patients.

## Results

**Quality control:** 41 people pass at 120 Hz and 43 at 30 Hz (6,567 and 6,700 trials kept). At
30 Hz, short dropouts are more often bridged by the gap filling.

**Row 4 (memorize vs listen), same 41 people and 5,224 trials:**

| | 120 Hz | 30 Hz | Drop [95% CI] |
|---|---|---|---|
| 1 trial | 0.711 | 0.712 | −0.001 [−0.002, 0.000] |
| 5 trials | 0.834 | 0.836 | −0.001 [−0.003, +0.001] |

On its own quality control (43 people), 30 Hz gives 0.707 for 1 trial and 0.822 for 5 trials.
(Corrected 27 Dec: the first run gave 0.704 and 0.822 with a different test split.)

**Row 6 (simulated MCI), same people and the same draws:**

| Planted change | 120 Hz median | 30 Hz median | Median drop [2.5–97.5%] |
|---|---|---|---|
| None | 0.51 | 0.53 | −0.02 [−0.08, +0.15] |
| Amnestic MCI, published size | 0.56 | 0.57 | −0.01 [−0.12, +0.14] |
| Multi-domain MCI, published size | 0.58 | 0.59 | −0.02 [−0.12, +0.07] |
| Amnestic × 2 | 0.74 | 0.74 | −0.01 [−0.07, +0.09] |
| Amnestic × 3 | 0.83 | 0.85 | −0.00 [−0.05, +0.03] |
| Amnestic × 4 | 0.93 | 0.93 | −0.01 [−0.03, +0.01] |

## What it shows

- **Row 9 is met.** At 30 Hz the AUC does not drop at all, for both rows.
- **Why this is expected:** the pupil's task-evoked response is slow. The pipeline keeps only
  changes below 4 Hz, and 30 samples per second captures that range fully.
- **A single draw can still move by up to ±0.15** at small effect sizes, because of the
  32-person splits. The median is the fair summary.

## Files

- `row9_sampling_rate.json`: all numbers.
- `row6_30hz_runs.csv` and `row6_30hz_summary.csv`: the row 6 runs at 30 Hz.
