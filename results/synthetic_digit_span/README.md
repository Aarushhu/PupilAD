# Synthetic digit span dataset: does the pipeline find a planted effect?

ELN rubric row 5 (synthetic verification). **Every person in these datasets is computer-generated.**

The real datasets contain only healthy people, so they cannot show whether the pipeline finds a
real group difference or invents one. Here the answer is known in advance: one group of made-up
people is given extra pupil dilation of a chosen size, and the pipeline has to find it without
being told who is in which group.

## How the test works

1. `pupilad synthetic-digitspan` makes 80 people (40 "healthy", 40 "planted", in random order)
   with 120 Hz recordings of both eyes in the same file layout as the real ds003838 data. It
   includes blinks, tracking loss and slow pupil drift. Group-level settings (average effects,
   their spread and correlation, trial-to-trial noise) come from this project's analysis of
   the real data; no real person's recording is copied.
2. The **planted effect** is extra memorize-minus-listen dilation at 5 digits, the "extra effort
   at low load" pattern of amnestic MCI (Granholm et al., 2017). Its size is set as Cohen's d,
   relative to how much this effect varies between real people (0.226 mm).
3. The **unchanged pipeline** that analysed the real recordings runs on the files: cleaning,
   quality control, features and LC Effort Index. It never reads the answer key
   (`ground_truth.tsv`).
4. `pupilad synthetic-score` reads the answer key and scores the result, using the shared
   evaluation code (`src/pupilad/evaluation.py`):
   - logistic regression on the four LC Effort Index features
   - a locked 80/20 split by person; only the 80% is used here, and the 20% stays unopened
   - 5-fold cross-validation
   - AUC with a 95% bootstrap confidence interval over people
   - a shuffled-label test that shows the AUC this exact procedure reaches by chance

The model and its inputs were fixed before any synthetic results were seen.

## Results

| Cohort | Planted | People scored (dev / test) | AUC [95% CI] | Chance AUC [middle 95%] | p | Sensitivity / specificity at the 85% threshold |
|---|---|---|---|---|---|---|
| `cohort_d0` | none (d = 0) | 57 / 15 | 0.22 [0.10, 0.35] | 0.49 [0.30, 0.65] | 1.0 | 0.86 / 0.04 |
| `cohort_d0p8` | 0.18 mm (d = 0.8) | 56 / 15 | 0.67 [0.52, 0.81] | 0.48 [0.26, 0.66] | 0.03 | 0.90 / 0.26 |
| `cohort_d2` | 0.45 mm (d = 2.0) | 55 / 14 | 0.80 [0.67, 0.91] | 0.48 [0.28, 0.65] | 0.005 | 0.88 / 0.48 |

- **No effect, nothing found.** With d = 0 the AUC is not above chance (p = 1.0), so the pipeline
  does not invent a difference. The AUC itself is below 0.5. The groups were generated the same
  way, so these labels are as random as any shuffle. By chance, this labelling has almost
  identical group averages on all four features (single-feature AUCs 0.50–0.53). In that
  situation, leaving people out of training pushes the model in the wrong direction, a known
  effect of cross-validation in small samples (Airola et al., 2011). That is why the score is
  compared with the shuffled-label chance level, not with 0.5. The seed was not changed to get
  a better-looking number.
- **Planted effects are found, and bigger effects are found more easily.** d = 0.8 gives AUC 0.67
  (p = 0.03) and d = 2.0 gives 0.80 (p = 0.005).
- **Row 5 target (AUC ≥ 0.95) is not reached at d = 2.0.** Two reasons:
  - each person's measured effect also carries trial-to-trial noise;
  - three of the four features carry no planted signal and add noise to the model.

  The sweep in [`../synthetic_sweep/`](../synthetic_sweep/) (480 cohorts) shows the median
  reaches 0.95 at d = 3 for every sample size. More people narrow the spread but barely raise
  the median.
- **Quality control did not use the labels.** It excluded only the people who were generated
  with poor tracking (8, 9 and 11 people), from both groups.

## Reproduce and verify

```bash
pupilad synthetic-digitspan --out cohort_d0p8 --n-per-group 40 --effect-d 0.8 --seed 102
# (d0: --effect-d 0.0 --seed 101; d2: --effect-d 2.0 --seed 103)
```

The same command always writes the same files. Each cohort folder here keeps the small files:
- `README.md` (data card)
- `generator_settings.json`
- `ground_truth.tsv` (answer key)
- `checksums.sha256` (SHA-256 of every data file)
- `row5_synthetic_verification.json` (full scores)

The recordings themselves (1.7 GB per cohort) are not in git; regenerate them and compare against
`checksums.sha256`. On 25 Dec 2026 the three cohorts were generated twice, and all 242 data files
per cohort were identical. The generator's fingerprint is `270be4a60760f57d`, from commit `3d1c678` (files written with LF line endings so the checksums verify on any OS).

## Limits

- Only one feature differs between groups. Real disease would change several features at once,
  and by unknown amounts.
- The LC Effort Index reference here is fitted on the whole cohort, planted people included,
  because a synthetic cohort has no separate healthy reference. This uses no labels.
- These are made-up people built from young healthy adults' data. The results show what the
  method can detect, not how PupilAD would perform on patients.
