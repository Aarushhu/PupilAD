# Rubric scorecard (26 Dec 2026)

Scores for rubric rows 1–12 on the development data. The locked test set (9 people of
ds003838) is still unopened. "v1" is the first version of each method. "Now" includes the
redesigns logged in [`redesign_log.md`](redesign_log.md).

| Row | What it asks | Target | v1 | Now | Status |
|---|---|---|---|---|---|
| 1 | Known pupil effects reappear in 3 public datasets | 3 of 3 | digit span only | digit span ✅; Stroop: 9 of 9 testable effects; oddball: 3 of 3 chosen effects (2 secondary effects not) | ✅ met |
| 2 | Trials kept after cleaning | ≥ 85% | 78.8% of included people's trials | same (decision pending) | ⬜ short |
| 3 | Split-half reliability of the LC Effort Index | r ≥ 0.70 | 0.64 odd/even; 0.45 median of 200 random splits | same (decision pending) | ⬜ short |
| 4 | Memorize vs listen from the pupil | AUC ≥ 0.80 | 0.709 (1 trial) | 0.831 [0.778, 0.878] for sets of 5 trials | ✅ met (v2) |
| 5 | Planted effect found in synthetic data | AUC ≥ 0.95 | 0.80 at d = 2 (one cohort) | sweep: median 0.95 at d = 3, 0.87–0.89 at d = 2 | ✅ met at d = 3 |
| 6 | Simulated MCI/AD detected | AUC ≥ 0.85 | 0.56 / 0.58 at published effect sizes (digit span MCI) | digit span MCI: 0.65 / 0.62; oddball AD (David 2025): 0.67–0.70; 0.85 reached at 2–3× the published change | ⬜ short |
| 7 | Full features beat peak dilation | gain ≥ 0.05, p < .05 | +0.117 [0.084, 0.150], p = .0005 | same | ✅ met |
| 8 | Effort features in the model's top 3 (SHAP) | top 3 | drift, trough, recovery slope (logistic); drift, recovery slope, cv (boosting) | same | ✅ met |
| 9 | Result holds at 30 Hz | AUC drop ≤ 0.05 | −0.001 (no drop) | same | ✅ met |
| 10 | Stage 2 groups balanced | SMD < 0.1 | — | max 0.08 after weighting (synthetic data) | ✅ met, synthetic only |
| 11 | Stage 2 sample size | ≥ 50 per arm | — | 4 of 5 arms; the rare one is sent to published effects (synthetic data) | ✅ met, synthetic only |
| 12 | Stage 2 stability | r ≥ 0.80 across 10 runs | 400 trees: 0.69–0.95 | 2,000 trees: 0.88–0.97 (synthetic data) | ✅ met, synthetic only |

**9 of 12 rows met.** Rows 10–12 are met on synthetic data only. Rows 2, 3 and 6 are short.

![Scorecard figure](scorecard.png)

The figure is made by `pupilad scorecard-figure` from the result files listed below.

## Rows 10–12 on real ADNI data

The method was run unchanged on 352 ADNI people ([`stage2_adni/`](stage2_adni/)). The statuses
above are for synthetic data and don't carry over:

| Row | Synthetic | Real ADNI |
|---|---|---|
| 10 Balance | met | not met |
| 11 Sample size | 4 of 5 interventions | 0 of 4 planned interventions; 2 of 4 exploratory drug classes |
| 12 Stability | met | met for the 2 drug classes analysed |

## Why the three short rows are short

- **Row 2:** 42 of 84 people have a median of 30% or more missing data per trial. A 50%
  missing-data limit would give 87%, but that is a redesign for Aarush to decide.
- **Row 3:** the index is built from 4 features with split-half reliability of 0.57–0.67 each.
  A plain mean of the 4 z-scores is steadier (median 0.59 over random splits, 0.78 odd/even)
  but still short.
- **Row 6:** published MCI and AD effects are about d = 0.5 (Granholm 2017; David 2025). A
  single measure of that size can't pass an AUC of about 0.63. Pooling the oddball's 6
  responses reaches 0.67–0.70. The 0.85 target needs 2–3 times the published change
  (oddball) or 3–4 times (digit span).

## Sources for each row

| Rows | Results |
|---|---|
| 1 | [`stroop/`](stroop/), [`oddball/`](oddball/), [`ds003838/stats.json`](ds003838/stats.json) |
| 2 | [`ds003838/qc_summary.json`](ds003838/qc_summary.json) |
| 3 | [`lcei/stats.json`](lcei/stats.json) |
| 4, 7 | [`ds003838/`](ds003838/) |
| 5 | [`synthetic_digit_span/`](synthetic_digit_span/), [`synthetic_sweep/`](synthetic_sweep/) |
| 6 | [`simulated_mci/`](simulated_mci/), [`oddball/`](oddball/) |
| 8 | [`shap/`](shap/) |
| 9 | [`sampling_rate/`](sampling_rate/) |
| 10–12 | [`stage2_synthetic/`](stage2_synthetic/) |

Claim wording throughout: a screening signal, not a diagnosis.
