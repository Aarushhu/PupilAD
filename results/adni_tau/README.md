# pTau217 and cognition in ADNI

Reproduce with `make tau-bridge` (needs the ADNI tables listed below in `data/adni/`, which is not shared). All numbers are in `stats.json`.

## Method

- **pTau217:** Fujirebio Lumipulse plasma pTau217 (`UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv`, `pT217_F`, pg/mL), first draw per participant. 1,303 participants.
- **Cognition:** MMSE, MoCA, ADAS-Cog13, CDR sum of boxes, Logical Memory delayed recall, Trails B time, digit span forward and backward. For each person, the test closest to the blood draw, within 90 days.
- **Statistics:** Spearman rho with 95% percentile bootstrap CIs (10,000 resamples), Holm correction across the 8 scores. Chosen before looking at the results.
- **Sensitivity checks:** partial Spearman adjusted for age; cognitively normal (CN) participants only; C2N PrecivityAD2 pT217/npT217 ratio as a second assay, excluding samples flagged at the detection limit, contaminated or insufficient.

## Results

| Score | n | rho [95% CI] | Age-adjusted rho | CN only rho |
|---|---|---|---|---|
| MMSE | 1130 | −0.45 [−0.50, −0.40] | −0.42 | −0.03 (ns) |
| MoCA | 954 | −0.40 [−0.46, −0.34] | −0.34 | −0.07 (ns) |
| ADAS-Cog13 | 1237 | +0.52 [+0.47, +0.56] | +0.46 | +0.15 |
| CDR-SB | 1126 | +0.51 [+0.47, +0.56] | +0.49 | +0.10 (ns) |
| Logical Memory delayed | 1085 | −0.46 [−0.51, −0.41] | −0.44 | +0.01 (ns) |
| Trails B time | 1215 | +0.40 [+0.35, +0.44] | +0.32 | +0.19 |
| Digit span forward | 149 | −0.18 [−0.34, −0.00] | −0.18 | +0.20 (ns, n=71) |
| Digit span backward | 149 | −0.21 [−0.36, −0.05] | −0.22 | +0.08 (ns, n=71) |

All 8 scores correlate with pTau217 in the expected direction after Holm correction (higher pTau217, worse cognition). Age adjustment shrinks them only slightly. The C2N assay agrees: all 6 scores it can be matched to are significant in the same direction, |rho| 0.34–0.47 (n = 256–280).

## What this does and does not show

- **The correlations are mostly driven by diagnosis.** Within cognitively normal people, only ADAS-Cog13 (+0.15) and Trails B (+0.19) stay significant, and both are weak. pTau217 tracks cognition mainly because it separates people who already have MCI or dementia.
- **Digit span is the weakest link.** It is the score closest to the ds003838 pupil task, but ADNI collected it only in ADNI1, so n = 149, and the forward-span CI just touches zero (upper bound −0.004). Treat it as suggestive, not established.
- **This involves no pupil data.** It shows that the cognitive measures the pupil task targets relate to pTau217 in a published cohort. It does not show that pupil measures relate to pTau217 or to LC integrity.
- **Trails B is capped at 300 s** in ADNI, so slow participants are tied at the ceiling. Spearman handles ties, but the linear fit in the scatter plot does not model it.
- **MoCA and digit span never co-occur** (different ADNI phases), so their cell in the correlation matrix is blank.

## Files

- `correlation_matrix.csv`, `fig1_correlation_matrix.png`: Spearman matrix of pTau217 and the 8 scores (pairwise complete).
- `fig2_forest.png`: rho and 95% CI for each score, three analyses. Hollow markers are not significant after Holm.
- `fig3_scatter.png`: each score against pTau217 by diagnosis, with a linear fit on log pTau217 and its 95% bootstrap CI.
- `stats.json`: every number above, plus sample description and the C2N results.

ADNI tables used: `UPENN_PLASMA_FUJIREBIO_QUANTERIX`, `C2N_PRECIVITYAD2_PLASMA`, `MMSE`, `MOCA`, `ADAS`, `CDR`, `NEUROBAT`, `DXSUM`, `PTDEMOG`.
