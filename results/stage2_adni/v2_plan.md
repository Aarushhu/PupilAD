# Stage 2 on ADNI: plan for v2 (for Aarush to approve)

Written 27 Dec 2026, **before** any v2 run. This plan is committed first, so its git date shows
that each choice was made before the results were seen. Nothing in it has been run yet.

## Why a v2

The v1 run ([`README.md`](README.md)) shows the method works on synthetic data, but on real
ADNI data rows 10 and 11 are not met. The causes are in the data, not the code:

- Only 352 people have two pTau217 draws at least a year apart, so groups are small.
- People on cholinesterase inhibitors are already impaired, so they can't be balanced against
  healthy people.
- Years of follow-up is used as a covariate, but it is measured after the drug exposure.

**What v2 can't fix:** ADNI doesn't record exercise or cognitive training, and nobody takes
atomoxetine. Row 11 asks for 50 people per arm for all four planned interventions, so it **can't
be fully met on ADNI under any change**. At best, sleep reaches 50. This is a finding to report:
Phase 2 needs a dataset that records exercise and sleep.

## Ground rules

1. Each change below is approved or rejected by Aarush **before** anything is rerun.
2. Step A1 counts people only. No outcome values are read or printed until the v2 settings are
   fixed and committed.
3. The thresholds stay the same: SMD < 0.1, ≥ 50 per arm before and after trimming, overlap
   0.05–0.95, 2,000 trees, 10 seeds, median r ≥ 0.80.
4. The exposure list stays the same (planned, exploratory, PPI as negative control).
5. v1 results stay in the repo. v2 is reported next to them, and each change goes into
   [`../redesign_log.md`](../redesign_log.md).
6. ADNI files stay in `data/adni/` on the other laptop. Only group totals are committed.

## The three changes

### A. A tau measure with more people (rows 10 and 11)

**A1, counts only.** For each candidate outcome, count the people with two or more
measurements at least 1 year apart, and the arm sizes for each exposure after complete cases.
Write counts only, never values.

| Candidate | Where in ADNI | Why |
|---|---|---|
| Plasma pTau217 (current) | `UPENN_PLASMA_FUJIREBIO_QUANTERIX` | most specific to Alzheimer's |
| Plasma pTau181 | the plasma pTau181 table (check the exact file name in the ADNI download list) | measured in more people |
| CSF pTau181 | `UPENNBIOMK` (`PTAU`) | the largest number of measures, but needs a lumbar puncture |

**A2, choice rule (fixed now).** Use the measure with the largest smaller arm for the planned
sleep comparison. If two are within 10 people, keep pTau217. The rest of the method is unchanged,
and the outcome is still the yearly change in log tau, in SD units.

### B. Cholinesterase inhibitors: compare like with like (row 10)

Restrict this one comparison to people with MCI or dementia at the first draw (ADNI diagnosis,
`DXSUM`, within 180 days). Healthy people almost never take these drugs, so including them makes
balance impossible. The other exposures keep the whole cohort.

### C. Remove years of follow-up as a covariate (all exposures)

The outcome is already per year. Years of follow-up depends on who came back, which can depend
on health after the exposure, so adjusting for it can bias the comparison. **This doesn't fix bias
from people dropping out.** It also leaves one fewer covariate to balance in row 10, so any
improvement in row 10 may come partly from that, and the write-up must say so. The year of the first
draw stays as a covariate.

## What v2 will report

- For each exposure: counts, balance before and after, effect with 95% CI, regression check,
  and 10-seed stability. The same as v1.
- The scorecard shows v2 as "now" and v1 next to it, as for the other rows.
- **No re-tuning after v2.** If statins are still just over 0.1, that is reported as it is.

## Decisions for Aarush

1. Approve change A (more people, choice rule A2): yes / no
2. Approve change B (cholinesterase inhibitors in MCI and dementia only): yes / no
3. Approve change C (drop years of follow-up): yes / no
4. Agree on the framing: row 11 can't be fully met on ADNI, because the planned interventions
   aren't recorded: yes / no

## Steps once approved (on the laptop with the ADNI data)

| # | Step | Done when |
|---|---|---|
| 1 | Write the approved answers into this file and commit it | commit pushed |
| 2 | Add the approved changes to `src/pupilad/stage2/adni.py`, with tests on made-up data | tests pass |
| 3 | Run A1 (counts only), apply rule A2, write the counts to `v2_counts.json` and commit | outcome fixed in git |
| 4 | Run v2 once: `pupilad stage2-adni` | `stage2_adni_v2.json` |
| 5 | Update this folder's README, the redesign log, the scorecard and its figure | pushed |
| 6 | Write the ELN entry in your own words and log AI use | ELN updated |

About half a day. It fits in the 27–29 Dec slot, before the 4 Jan freeze.
