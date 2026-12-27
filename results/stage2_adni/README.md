# Stage 2 on real ADNI data (rubric rows 10, 11 and 12)

The method, thresholds and code are those of the [synthetic run](../stage2_synthetic/). Only the
people are real. Rerun with `pupilad stage2-adni` (under a minute; needs `PTDEMOG`, `APOERES`,
`RECCMEDS`, `NPI`, `NPIQ`, `CDR`, `MMSE` and `UPENN_PLASMA_FUJIREBIO_QUANTERIX` in `data/adni/`,
which is not shared). Code: [`src/pupilad/stage2/adni.py`](../../src/pupilad/stage2/adni.py).

**These are observational comparisons. They are not evidence that any drug works or harms.**

- **People:** 352 with two pTau217 draws at least 1 year apart (median follow-up 4.2 years); 334
  with complete covariates.
- **Outcome:** yearly change in log pTau217, in SD units (lower = better).
- **Exposures:** fixed after counting people, before looking at any outcome.

| Exposure | Role | Exposed / not | Inside overlap | Max SMD before → after | Forest estimate [95% CI] | Stability, median r (min) |
|---|---|---|---|---|---|---|
| Exercise, cognitive training | planned | not recorded in ADNI | | | | |
| Atomoxetine | planned | 0 / 334 | | | | |
| Good sleep (stand-in) | planned | 278 / 53 | 213 / 46 | too few | | |
| Cholinesterase inhibitor | exploratory | 73 / 261 | 60 / 65 | 1.17 → 0.50 | not interpretable (unbalanced) | 0.90 (0.67) |
| SSRI | exploratory | 52 / 282 | 42 / 220 | too few | | |
| Beta blocker | exploratory | 56 / 278 | 49 / 216 | too few | | |
| Statin | exploratory | 163 / 171 | 163 / 171 | 0.37 → 0.102 | +0.16 [−0.14, +0.46] | 0.83 (0.41) |
| Acid reflux drug (PPI) | negative control | 53 / 281 | 48 / 238 | too few | | |

- **Row 11 (≥ 50 per arm): not met for any planned intervention.** All four go to published
  effect sizes, as the plan says. Two exploratory drug classes had enough people.
- **Row 10 (SMD < 0.1): not met.** Cholinesterase inhibitors are given to people who are already
  impaired, and weighting can't fix that. Statins just miss (0.102).
- **Row 12 (r ≥ 0.80): met** for both classes analysed, but the worst statin seed pair is 0.41.
- **No effect was detected.** The statin interval includes zero, and plain regression agrees
  (+0.12 [−0.14, +0.37]).

## Limits

- The negative control fell just short of 50 people, so there is no false-alarm check on real data.
- ADNI has no pupil data, so the LC Effort Index could not be used. The link from the index to
  treatment response is untested on real people.
- "Good sleep" means no sleep disturbance on the NPI or NPI-Q, not a sleep intervention.
- Drug users were already taking the drug at the first draw, and only people who came back for a
  second draw are included.
- No cut-off was changed after seeing these results.
