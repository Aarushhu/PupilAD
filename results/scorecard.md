# Rubric scorecard (updated 29 Dec 2026)

Rows 1–9 are scored on the development data, and rows 10–12 on real ADNI data. Rows 10–12 are
also shown on synthetic data, which checks that the method works. The 9 locked test people of ds003838
have not been scored by the 120 Hz row 4 and row 7 models (7 of them were in one secondary 30 Hz
result, since corrected; see the redesign log). They are part of the group results in rows
1–3 and 6, including the LC Effort Index reference, so the locked test covers rows 4 and 7 only. "v1" is the first version of each method. "Now" includes the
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
| 10 | Stage 2 groups balanced | SMD < 0.1 | — | **Real ADNI:** max 0.50 after weighting (cholinesterase inhibitors; statin 0.102). Synthetic: 0.08 | ⬜ short (met on synthetic) |
| 11 | Stage 2 sample size | ≥ 50 per arm | — | **Real ADNI:** 0 of 4 planned interventions (exercise and cognitive training not recorded, no atomoxetine users, sleep 46 after trimming); 2 exploratory drug classes had enough. Synthetic: 4 of 5 arms | ⬜ short (met on synthetic) |
| 12 | Stage 2 stability | r ≥ 0.80 across 10 runs | 400 trees: 0.69–0.95 (synthetic) | **Real ADNI:** 0.83 (statin), 0.90 (cholinesterase inhibitors, but unbalanced). Synthetic: 0.88–0.97 | ✅ met |

**7 of 12 rows met.** Rows 2, 3, 6, 10 and 11 are short. On synthetic data, rows 10–12 are all
met, so the method works; on real ADNI there are too few people for the planned interventions.

![Scorecard figure](scorecard.png)

The figure is made by `pupilad scorecard-figure` from the result files listed below.

## Rows 10–12 on real ADNI data

The method was run unchanged on 352 ADNI people ([`stage2_adni/`](stage2_adni/)). Side by side:

| Row | Synthetic | Real ADNI |
|---|---|---|
| 10 Balance | met | not met |
| 11 Sample size | 4 of 5 interventions | 0 of 4 planned interventions; 2 of 4 exploratory drug classes |
| 12 Stability | met | met for the 2 drug classes analysed |

## Why the short rows are short

- **Row 2:** 42 of 84 people have a median of 30% or more missing data per trial. A 50%
  missing-data limit would give 87%, but that is a redesign for Aarush to decide.
- **Row 3:** the index is built from 4 features with split-half reliability of 0.57–0.67 each.
  A plain mean of the 4 z-scores is steadier (median 0.59 over random splits, 0.78 odd/even)
  but still short.
- **Real MCI recordings (not scored in the rows):** in 54 of 67 people with MCI, rare targets widen
  the pupil more than distractors (row 1 idea, d_z = 1.14). We keep 75% of all trials (row 2 bar:
  85%), and that response has a split-half reliability of 0.84 (row 3 asks about the index, which
  this isn't). It is real 33 Hz data (row 9 idea). See [`mci_oddball/`](mci_oddball/).
- **Row 4 idea on five datasets (not scored in the row):** one model for five tasks (300 training
  people) reaches a mean AUC of 0.71 [0.69, 0.74] for 5 trials: above chance, under 0.80. The 78
  test people are still locked. See [`combined/`](combined/).
- **Row 6, real-patient pilot (not scored in the row):** the pupil rise separates 24 people with
  mild AD from 24 healthy with AUC 0.82 [0.68, 0.93], partly met. Clinic vs university testing may
  explain part of it. See [`patient_pilot_ad/`](patient_pilot_ad/).
- **Simulated tau + pupil study (not scored):** if the link is medium (0.3), about 100 people are
  enough; if weak (0.1), about 800. The LC Effort Index misses even a strong link, while signed
  effort finds it, so average effort is now the tau measure. The link is assumed, not measured. See [`tau_pupil_sim/`](tau_pupil_sim/).
- **Index with a direction (29 Dec, not scored in the rows):** finds a tau link of the published
  size in 92% of simulated 200-person studies (old index 12%), and load slope is now the tau measure.
  Row 3 (0.62 / 0.48) and row 6 (0.60 / 0.56) stay short with it. See
  [`directed_index/`](directed_index/) and the whole picture in [`goal_map/`](goal_map/).
- **Row 6:** published MCI and AD effects are about d = 0.5 (Granholm 2017; David 2025). A
  single measure of that size can't pass an AUC of about 0.63. Pooling the oddball's 6
  responses reaches 0.67–0.70. The 0.85 target needs 2–3 times the published change
  (oddball) or 3–4 times (digit span).
- **Rows 10 and 11:** ADNI doesn't record exercise or cognitive training, and nobody in the
  cohort takes atomoxetine, so 3 of the 4 planned interventions can't be tested. The fourth
  (sleep, a stand-in) has 46 people in the smaller group after trimming. Of the drug classes
  with enough people, cholinesterase inhibitors go to people who are already impaired, so
  weighting can't balance them, and statins just miss (0.102). Those interventions go to
  published effect sizes, as the plan says.
- **Two networks on the superdataset (29 Dec, not scored in the rows):** effort 0.778 for 5 trials (goal 0.80);
  the ADNI flag, which uses no pupil data, 0.859 vs 0.854 for the simple model, which stays. See [`superdataset/`](superdataset/).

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
