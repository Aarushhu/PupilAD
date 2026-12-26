# Stage 2 on synthetic data (rubric rows 10, 11 and 12)

**Synthetic only.** The ADNI approval is not on record, so this runs on 1,200 made-up people
with planted effects. It shows the method works, as the plan's fallback says. The planted
effects are scenario values for testing. They are not estimates of what any intervention
does, and they are not taken from studies. Running it on real ADNI data is Phase 2.

Rerun with `pupilad stage2-synthetic` (about 30 minutes). Code:
[`src/pupilad/stage2/synthetic.py`](../../src/pupilad/stage2/synthetic.py).

## Method

For each intervention (the others are covariates):
1. **Row 11:** at least 50 treated and 50 untreated, before and after overlap trimming.
   Otherwise the plan says to use published effect sizes.
2. **Overlap:** propensity from cross-fitted gradient boosting. People outside 0.05–0.95 are
   trimmed.
3. **Row 10:** standardized mean difference (SMD) of every covariate after inverse-propensity
   weighting; all must be under 0.1.
4. **Causal forest** (EconML CausalForestDML, 2,000 trees): average effect with a 95% CI, and
   per-person effects.
5. **Row 12:** refit with 10 seeds. The median correlation of per-person effects across the 45
   seed pairs must be at least 0.80.

## Results

| Intervention | Planted | Estimate [95% CI] | Max SMD before → after | Stability, median r (min) |
|---|---|---|---|---|
| Exercise (bigger with higher LCEI) | −0.26 | −0.21 [−0.41, −0.01] | 0.54 → 0.08 | 0.97 (0.96) |
| Cognitive training | −0.10 | −0.07 [−0.26, +0.12] | 0.45 → 0.04 | 0.88 (0.66) |
| Sleep (bigger with APOE4) | −0.19 | −0.13 [−0.32, +0.06] | 0.25 → 0.08 | 0.94 (0.87) |
| Atomoxetine (rare) | −0.30 | not estimated: 64 treated, 32 inside the overlap range | | |
| Placebo (no effect) | 0 | +0.02 [−0.17, +0.22] | 0.48 → 0.03 | 0.91 (0.73) |

- **Row 10 (SMD < 0.1): met** for every intervention analysed.
- **Row 11 (≥ 50 per arm): met** for 4 of 5. Atomoxetine is routed to published effect sizes,
  as the plan says for small groups.
- **Row 12 (r ≥ 0.80): met** for every intervention analysed (median pair r 0.88–0.97).
- **Recovery:** every CI covers the planted value, and the placebo is correctly null. Only
  exercise is large enough to be detected at this size. The −0.10 and −0.19 effects have CIs
  that include zero, so 1,200 people is too few to detect effects that small.
- The planted differences between people are found for exercise (r = 0.80 with the planted
  per-person effect) but not for sleep (r = 0.13). The APOE4 difference of 0.10 is too small
  to see.

## Change made after the first run

The first run used 400 trees. Per-person effects then varied more between seeds: median r
0.69–0.95, and row 12 was not met for 3 of 5 interventions. More trees reduce that Monte Carlo
noise without changing the method, so the final run uses 2,000 trees. The rule that the
50-per-arm count also applies after overlap trimming was added at the same time. Before it,
atomoxetine was analysed with only 38% of people kept, and balance failed (SMD 0.49). Both
changes are in `results/redesign_log.md`.
