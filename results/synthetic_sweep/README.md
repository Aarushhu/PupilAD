# Effect size × sample size sweep (rubric row 5)

How big must a planted effect be, and how many people are needed, before the pipeline
reaches the row 5 target of AUC ≥ 0.95? **Every person here is computer-generated.**

## What was run

- **Grid:** 8 effect sizes (d = 0, 0.5, 1, 1.5, 2, 2.5, 3, 4) × 3 sample sizes (40, 80 and 160
  people per group) × 20 repeats with different seeds. That makes 480 cohorts.
- **What d means:** the planted effect is extra low-load (5-digit) effort, d × 0.226 mm. 0.226 mm
  is the between-person SD of that effect in ds003838.
- **Scoring:** the same as the three showcase cohorts in
  [`../synthetic_digit_span/`](../synthetic_digit_span/).
  - The LC Effort Index is fitted to the cohort.
  - The model is logistic regression on its four features.
  - Each repeat gets a person-level 80/20 split, then 5-fold grouped cross-validation on the 80%.
  - The 20 repeats replace the bootstrap CI and the permutation test.
  - `share_above_null_95` compares each cohort with the d = 0 cohorts of the same size.
- **Command:** `pupilad synthetic-sweep --out results/synthetic_sweep`. The results are
  repeatable: every seed is listed in `runs.csv`.

### Fast mode, and how it was checked

A full cohort (120 Hz samples, cleaning, quality control) takes about 9 minutes and 1.8 GB per
80 people. That is too slow for 480 cohorts. The sweep uses a "fast mode" in
[`src/pupilad/synthetic/sweep.py`](../../src/pupilad/synthetic/sweep.py) instead:

- It makes **the same people** as the full generator: the same seed gives the same planted
  effects, recall and tracking quality, and an identical answer key (tested).
- It skips the samples. Each trial's end-of-sequence dilation and whether it survives quality
  control are drawn directly, using values measured on the three full cohorts (212 people,
  31,069 kept trials):
  - trial noise of 0.41, 0.45 and 0.47 mm at loads 5, 9 and 13;
  - a keep rate that falls with tracking loss;
  - poor trackers excluded.
- The LC Effort Index and evaluation code are unchanged.

Fast mode against the full pipeline, for the same people
([`fast_mode_validation.json`](fast_mode_validation.json), 20 noise draws each):

| Cohort | People scored (full / fast) | Kept trials per person (full / fast) | Full-pipeline AUC | Fast-mode AUC, median [range] |
|---|---|---|---|---|
| d = 0 | 72 / 72 | 147.1 / 146.8 | 0.22 | 0.41 [0.29, 0.55] |
| d = 0.8 | 71 / 71 | 146.6 / 147.7 | 0.67 | 0.58 [0.47, 0.67] |
| d = 2 | 69 / 69 | 145.9 / 145.8 | 0.80 | 0.82 [0.71, 0.91] |

- **Planted feature (low-load effort alone):** the full-pipeline AUC falls inside the fast-mode
  range for all three cohorts, at the 10th, 95th and 55th percentiles.
- **Four-feature model:** the full-pipeline AUC is at the edge of the fast-mode range at d = 0
  and d = 0.8, on opposite sides, so there is no consistent bias.
- **One known difference:** the capacity-point feature is measured less reliably in the full
  pipeline. Its correlation with the person's own noise-free value is 0.42–0.62 in the full
  pipeline and 0.66–0.83 in fast mode. That feature carries no planted signal.

## Results

Cross-validated AUC, median over 20 cohorts [2.5th–97.5th percentile]:

| d (planted mm) | 40 per group | 80 per group | 160 per group |
|---|---|---|---|
| 0 (0) | 0.48 [0.36, 0.71] | 0.51 [0.30, 0.61] | 0.51 [0.43, 0.57] |
| 0.5 (0.11) | 0.59 [0.32, 0.72] | 0.57 [0.50, 0.66] | 0.59 [0.50, 0.69] |
| 1 (0.23) | 0.68 [0.59, 0.87] | 0.72 [0.66, 0.79] | 0.72 [0.67, 0.77] |
| 1.5 (0.34) | 0.81 [0.72, 0.86] | 0.80 [0.73, 0.86] | 0.81 [0.76, 0.86] |
| 2 (0.45) | 0.87 [0.71, 0.94] | 0.88 [0.81, 0.93] | 0.89 [0.86, 0.93] |
| 2.5 (0.57) | 0.92 [0.83, 0.97] | 0.93 [0.89, 0.97] | 0.93 [0.91, 0.95] |
| 3 (0.68) | 0.95 [0.88, 1.00] | 0.96 [0.93, 0.98] | 0.96 [0.95, 0.98] |
| 4 (0.91) | 0.99 [0.96, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] |

Share of the 20 cohorts that reached AUC ≥ 0.95:

| d | 40 per group | 80 per group | 160 per group |
|---|---|---|---|
| ≤ 2 | 0 | 0 | 0 |
| 2.5 | 0.15 | 0.20 | 0.05 |
| 3 | 0.55 | 0.70 | 0.95 |
| 4 | 1.00 | 1.00 | 1.00 |

Full numbers, including the planted feature on its own, are in [`summary.csv`](summary.csv). Each
cohort is in [`runs.csv`](runs.csv).

## What it shows

1. **Nothing is found when nothing is planted.** The median at d = 0 is 0.48–0.51 at every
   size.
2. **Small cohorts can look good by chance.** With 40 people per group, the top 2.5% of null cohorts
   reached AUC 0.70 or more, which is why single cohorts are compared with a shuffled-label null.
3. **Effect size sets the ceiling, and sample size mostly narrows the spread.**
   - At d = 2 the median only moves from 0.87 to 0.89 between 40 and 160 people per group.
   - Each person's low-load effort is measured with about 0.13 mm of trial noise on top of the
     0.23 mm spread between people. That limits how well any number of people can separate the
     groups.
   - The way to raise the ceiling is more trials per person, not more people.
4. **Where 0.95 is reached:**
   - The median reaches it at d = 3 (0.68 mm) for every sample size.
   - 95% or more of cohorts reach it at d = 3 with 160 people per group, and at d = 4 with any
     size.
   - The showcase d = 2 cohort's 0.80 is within the d = 2 range at 40 per group (0.71–0.94).
5. **The three extra features cost a little.** The planted feature on its own scores slightly
   higher than the four-feature model at d ≤ 2.5 (for example 0.90 vs 0.87 at d = 2, 40 per
   group).
6. **Detection is much easier than 0.95.** A d = 1 effect is above the null in every cohort
   at 80 or more per group, and d = 1.5 is above it at every size.

## Limits

- Fast mode is a model of the full pipeline, checked on three cohorts. It reproduces the
  people, the exclusions, the trial counts and the planted feature's AUC. The capacity-point
  feature is cleaner than in the full pipeline (see above).
- The planted d is chosen by us. Whether real MCI or AD produces an effect this large is not
  known from this test. That question belongs to row 6 (simulated MCI/AD from published
  effect sizes).
- The trial design (162 trials, 3 loads) is held fixed at the ds003838 design.
