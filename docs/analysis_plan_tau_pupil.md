# Analysis plan for steps 2–4 of `plan_tau_pupil.md`

Written 27 Dec 2026, **before any of these datasets was scored**. This file is committed first,
so its git date shows the measures, tests and pass/fail rules came before the results. Any change
after scoring is a logged redesign in `results/redesign_log.md`, and the original result is kept.

## Corrections before scoring (27 Dec 2026)

Made after looking at the files' structure only (columns, counts, sample timing, validity codes).
No pupil response, group comparison or test had been computed. The first version is `c0e12b7`.

| What | First version | Now | Why |
|---|---|---|---|
| Step 3 baseline | last 0.5 s of the mask | all 7 mask samples (about 0.2 s) | the shared file has only the last 0.2 s of the 2 s mask |
| Step 3 trials | 120 per person, 8,040 in total | up to 119 per person, 7,970 in total | trial 1 is missing for everyone, and a few people have 118 trials |
| Step 3 missing samples | not stated | validity code above 0 = missing | invalid samples are stored as a size of 0 or less, not as blanks |
| Step 4 pupil side | depends on diagnosis | depends on diagnosis **and MMSE** | the agreed design (`plan_tau_pupil.md`) |
| Step 4 digit span | not used | exploratory check | the agreed design; 152 people in ADNI have digit span within a year of a pTau217 draw |

Approvals recorded 27 Dec 2026: the adult sponsor OK'd both patient datasets, and use of the
downloaded ADNI data is approved. Aarush approved this plan before step 2 was run.

Clarification before step 2: the CI resamples people **within each group**, as the rule below says.
The shared `auc_with_ci` resamples everyone together, so its CI is reported next to it. The file's
last 7 rows have a label but no data, and are dropped. Column names: `group`, `MMSE`,
`digit.forward`, `digit.backward`, `pupil.counting`, `pupil.forward`, `pupil.backward`.

### Clarifications before step 3 was scored (27 Dec 2026)

Made from the timing and validity codes only.
- **Cleaning runs on each person's whole session with its real timestamps**, not trial by trial.
  `clean_signal` needs at least 100 samples and a trial has about 75, so cleaning trials one at a
  time would have blanked every trial. The unrecorded 1.8 s between trials is longer than the 0.5 s
  fill limit, so it is never filled in.
- Samples outside 1.5–9 mm are missing, as in ds003838 (Kret & Sjak-Shie, 2019). This is about 2%
  of valid samples. The result without this limit is reported as a sensitivity check.
- A sample counts as missing after the 100 ms padding and before gap filling, when neither eye is
  usable. A trial should have 74 samples (7 + 67), and samples that are absent count as missing.
- Averaging "both eyes, otherwise the valid eye" can add a jump when one eye drops out, because the
  two eyes differ in size. A sensitivity check first shifts each eye to the person's two-eye mean.

### Clarifications before step 4 was run (27 Dec 2026)

Made after counting the ADNI people (1,100 complete: 589 cognitively normal, 325 MCI, 186 dementia;
149 of them also have digit span) and testing the code on made-up inputs. No tau average, regression
or simulated result had been computed.

**Choices the plan left open**
- ADNI diagnosis, MMSE and age are the visit nearest to the draw, within 90 days (as in the
  existing tau analysis). Log is the natural log. Age is years from birth date to the draw.
- MMSE is rounded and kept within 0-30. The part of the rise that diagnosis and MMSE don't explain
  has the same spread in every diagnosis (from step 2's healthy group).
- **"Planted direction" at ρ = 0:** nothing is planted, so a false alarm in either direction counts.
- **False alarm rule:** it applies to each of the 5 sample sizes. Any size outside 3.6-6.4% is
  reported as a failure. With 5 checks, a chance failure is more likely than with one, so the
  pooled rate is reported too.
- **The gap and MMSE scenarios can't change the main result.** The regression adjusts for diagnosis
  and MMSE, so it removes whatever gap or slope we plant. They only change the plain correlation.
  The main result therefore depends on ρ and the sample size.
- ρ is the link with the rise **as measured**, including its measurement noise.

**A change to the whole-pipeline part, for computing time**
- The plan asked for 200 studies of 200 people as full recordings: about 75 hours and 900 GB. The
  200 studies instead use the project's **fast mode** (`synthetic/sweep.py`), which skips the 120 Hz
  samples but runs the same LC Effort Index code. It was checked against full recordings before.
- As a check here, **two studies are also run as full recordings** (no link and strong link), with
  the same people. Both versions are reported.
- Each person's effort change is their simulated rise minus the healthy average, added at all three
  loads. The rise varies much more between people (0.75 mm, El Haj) than effort does in ds003838
  (0.23 mm). So everything is also run **rescaled** to the ds003838 spread, a harder test.
- The index reference is fitted on each study's cognitively normal people, and everyone is scored.
- The LC Effort Index has no sign: it grows with any unusual response, larger or smaller. So its
  planted direction is **positive**, and it may miss a link that a signed measure finds. Low-load
  effort and mean effort (signed, planted direction negative) are reported as secondary.

## Rules for all three steps

- **Primary vs exploratory.** Each step has one or two primary tests, decided here. Everything
  else is exploratory and is labelled so. No new primary test is added after seeing results.
- **Direction fixed in advance.** Where a test has a direction, it is stated below. AUCs are
  computed with that direction; we don't flip a score that comes out below 0.5.
- **Seeds and resampling.** Seed 0 everywhere. CIs are percentile bootstrap, 2,000 resamples,
  resampling people (stratified by group where there are groups). This is the same as
  `pupilad.evaluation.auc_with_ci`.
- **Checking the files.** Check each file's MD5 against `datasets.md` before anything else. If a
  column described in `datasets.md` is missing or named differently, write down the mapping in
  this file and commit it **before** computing any result.
- **Data handling.** Raw files and per-person tables stay in `data/` (ignored by git). Only group
  summaries, test results and figures go into `results/`. Step 0 (the adult sponsor's OK) must be
  recorded before steps 2 and 3 are run.
- **Wording.** A screening signal, not a diagnosis. Step 4 outputs are labelled "simulated".

## Step 2: mild Alzheimer's pilot (El Haj et al. 2022; 24 AD, 24 healthy)

**Data:** one row per person: group, MMSE, forward span, backward span, and mean pupil size (mm)
for counting, forward span and backward span. There are no raw traces, so the LC Effort Index
can't be computed. This step tests the **effort contrast** idea (hard − easy) on real patients.

**Measures** (per person):

| Name | Definition | Role |
|---|---|---|
| `rise_backward` | backward span − counting, mm | **primary** |
| `rise_forward` | forward span − counting, mm | secondary |
| `rise_backward_pct` | (backward − counting) / counting × 100 | sensitivity check for the setting problem (below) |
| `counting_mm` | counting pupil size | "shortcut" check: the setting and resting size, not effort |
| `mmse`, `span_backward` | from the file | behavioural comparisons |

Subtractive contrast is primary because it is the project's convention (Mathôt et al., 2018).

**Primary test.** Does `rise_backward` separate AD from healthy?
- Direction: **smaller rise = AD**. This is the published direction (El Haj et al. 2022) and the
  direction of David et al. (2025).
- Report: AUC with a 95% CI; Mann–Whitney U, two-sided p; Cohen's d with a 95% CI.

**Pass/fail for the primary test** (written to match the paper's Table 2, row 6):

| Result | Reading |
|---|---|
| AUC ≥ 0.85 and the CI's lower bound > 0.5 | meets the row 6 level, on real patients |
| 0.75 ≤ AUC < 0.85, lower bound > 0.5 | partly meets it |
| AUC < 0.75, or the lower bound ≤ 0.5 | doesn't meet it |

This is reported as a **pilot on real patients**, next to row 6. It doesn't replace row 6,
which is the simulated-profile test on the paper's own terms.

**The setting problem.** Patients were tested in a memory clinic and controls at a university,
so lighting and setting differ between groups. Pre-registered checks:
1. AUC of `counting_mm` alone (direction: smaller = AD). If it is **as high or higher** than the
   primary AUC, the write-up must say the setting could explain the result.
2. `rise_backward_pct`: if the percentage rise separates the groups much less well than the mm
   rise (an AUC lower by more than 0.10), the write-up must say the mm result may partly reflect
   the different resting size.
3. Exploratory: logistic regression of group on `rise_backward` + `counting_mm`, scored by
   leave-one-out cross-validation.

**Behavioural comparisons** (exploratory):
- AUC of MMSE alone. This is expected to be near 1, because MMSE was part of the diagnosis.
  Report it as an upper bound, not as a fair competitor.
- AUC of `span_backward` alone.
- Does the pupil add to behaviour? Compare `span_backward` alone with `span_backward` +
  `rise_backward`, each by leave-one-out cross-validation.

**Outputs:** `results/patient_pilot_ad/pilot.json` (group summaries and test results only) and
a figure of the rise by group.

## Step 3: MCI visual oddball (Martínez-Flores 2026; 67 MCI, Tobii 5L, 33 Hz)

**Data:** raw samples for both eyes, up to 119 trials per person (7,970 in total: 1,588 red
targets, 6,382 blue distractors). Each trial has the last 0.2 s of the grey mask (7 samples), then
the 2 s string, plus the authors' cleaned file (5,989 accepted trials).
There is **no healthy group**, so this step checks the pipeline on people with MCI. It does not
classify MCI vs healthy. MCI is never compared with healthy people from another dataset, because
the device and task would differ too.

**Cleaning:**
- A sample is missing if its validity code is above 0. Each person's session is cleaned as one
  recording (see the clarifications above).
- The project's `clean_signal` at the native 33 Hz (100 ms padding, 0.5 s gap fill, 4 Hz
  low-pass), on each eye.
- Then the mean of both eyes where both are valid, otherwise the valid eye.
- **No absolute baseline cut-off.** The 2.3 mm cut-off in ds003838 was set for young adults and
  a different tracker.
- **Units:** if the file gives mm, use subtractive mm. If not, use % of baseline, as in the
  auditory oddball.

**Trial measures:**
- Baseline: the mean of the 7 mask samples (about 0.2 s) before the string appears. This is
  shorter than the project's other baselines, so it is noisier; the write-up says so.
- **Response (primary):** the peak change from 0 to 2 s after the string appears. This is the
  same window as the auditory oddball (Kim et al.).
- Exploratory: the mean change from 0.5 to 2 s.

**Rejection rules (fixed now):**
- A trial is rejected if fewer than 4 of its 7 baseline samples are valid before gap filling.
- A trial is also rejected if more than 30% of its samples (baseline plus response window) are
  missing. This is the same limit as ds003838.
- A person is included if at least 50% of their trials are kept and they have at least 5 kept
  trials of each type. These are the same rules as the auditory oddball.

**Primary tests:**
1. **Targets widen the pupil more than distractors.** Per person, mean target response minus
   mean distractor response; a one-sample t-test of that difference.
   - Direction: target > distractor.
   - **Pass:** two-sided p < .05 with the mean difference > 0. Report d_z with a 95% CI.
2. **Our cleaning agrees with the authors'.** The per-person target − distractor difference from
   our cleaning against the same difference computed from the authors' cleaned file.
   - **Pass:** Pearson r ≥ 0.90. This is the same bar we used against the Stroop authors' table
     (we got r ≥ 0.996 there).

**Reported, not pass/fail:**
- **Trials kept:** our share, against the authors' 75.1% (5,989 of the 7,970 shared
  trials; 74.5% of all 8,040 recorded) and the project's 85%
  target (row 2). If ours differs from theirs by more than 10 percentage points, the write-up
  explains why.
- **Split-half reliability** of the target − distractor difference: odd vs even trials,
  Spearman–Brown corrected, against the row 3 bar of 0.70.
- **Rate:** this is real 33 Hz data, so it is a real-world counterpart to the row 9 check, which
  down-sampled 120 Hz data.

**Outputs:** `results/mci_oddball/summary.json` and a figure of the mean target and distractor
responses (group means only).

## Step 4: tau + pupil simulation

**What it can show:** whether the full pipeline would find a tau–pupil link of a given size, and
how many people a real study would need. **What it can't show:** that the link exists.

### 4.1 Tau side (needs `data/adni/`)

From ADNI, at each person's first plasma pTau217 draw:
- by diagnosis (cognitively normal, MCI, dementia): n, mean and SD of log pTau217, mean and SD
  of MMSE and age, and the diagnosis mix;
- a regression of log pTau217 on diagnosis, MMSE and age: coefficients and residual SD.

Commit these group summaries only, to `results/tau_pupil_sim/tau_side.json`. Hide any cell with
fewer than 10 people. The rest of step 4 then runs without ADNI files.

### 4.2 Pupil side

- **Primary, the conservative scenario:** a pupil-rise difference of d = 0.46 between AD and
  healthy (David et al. 2025), with MCI halfway. This is the effect size the project already
  uses for row 6.
- **Secondary, the large scenario:** the AD vs healthy difference observed in step 2 (El Haj et
  al. 2022), if step 2 has been run. If step 2 shows the setting problem, this scenario is
  reported with that warning.
- **MMSE:** the slope of the rise on MMSE comes from step 2's data, from one regression of
  `rise_backward` on group and MMSE, so the group gap isn't counted twice. MMSE is centred within
  diagnosis, so the group differences above stay as set. The slope rests on 48 people and is
  rough, so everything is **also run with a slope of 0**. Both are reported.
- **MCI is an assumption.** The MCI recordings have no healthy group and use another task, so they
  can't say how much MCI changes the digit span response.
- The SD of the rise within each group comes from step 2's healthy group, or from ds003838 if
  step 2 isn't available.

### 4.3 Made-up people

For each simulated person:
1. Draw a diagnosis from the ADNI mix, then age and MMSE from the 4.1 summaries.
2. Draw log pTau217 from the 4.1 regression.
3. Draw the pupil rise from 4.2, given the diagnosis and MMSE.
4. Add the **assumed link**: the part of the pupil rise not explained by diagnosis and MMSE is correlated
   with the part of log pTau217 not explained by diagnosis, MMSE and age, with correlation ρ.
   - Direction: higher tau goes with a smaller rise.
   - Strengths: ρ = 0 (none), 0.1 (weak), 0.3 (medium), 0.5 (strong). These are Cohen's (1988)
     conventions for r.

### 4.4 The analysis, run without the answers

**Primary test:** regress the pupil rise on log pTau217, adjusting for diagnosis, MMSE and age.
The link is "found" if the tau coefficient has two-sided p < .05 in the planted direction.
- Adjusting matters. Without it, tau and pupil would look linked even at ρ = 0, because both
  depend on diagnosis. The plain correlation is reported too, labelled "includes the shared
  link through diagnosis".
- **Sample sizes:** N = 50, 100, 200, 400, 800. There are 1,000 simulated studies for each
  combination of N and ρ (seed 0).

**Pass/fail:**
1. **No false links (must pass):** at ρ = 0, the share of studies that "find" a link must lie
   between 3.6% and 6.4%. That is 5% ± the binomial 95% range for 1,000 studies.
2. **Reported:** the share found (power) at each ρ and N, and the smallest N reaching 80% power
   for each ρ.
3. **Estimate check:** at ρ = 0.3 and N = 800, the median estimated coefficient must be within
   20% of the planted value.

**Digit span check (exploratory):** ADNI's backward span length (`DSPANBLTH`, `NEUROBAT`) within
365 days of a pTau217 draw, for the 152 people who have both. Add backward span to the 4.1
regression, and to the 4.2 regression from step 2's data. Then repeat the N = 200 studies with a
simulated span that both sides depend on and the analysis adjusts for. Report whether power or
false links change. These are mostly early ADNI participants, so the main result doesn't use it.

**The whole pipeline:** at N = 200, for each ρ, generate 50 simulated studies as full pupil
traces with the existing synthetic digit span generator. The planted per-person effort change
equals the simulated pupil rise. Run preprocessing, feature extraction and the LC Effort Index,
then the same regression with the index in place of the rise. Report the share found, next to the
summary-level result. This shows the full pipeline works end to end, not only the regression.

**Outputs:** `results/tau_pupil_sim/` (tau summaries, power table, figure), every file and figure
labelled "simulated".

## What gets reported where

| Step | Scorecard | Paper |
|---|---|---|
| 2 | A note next to row 6: "real-patient pilot", with AUC, CI and the setting warning | Results and Limitations |
| 3 | Notes next to rows 1, 2, 3 and 9 (real MCI data); not a separate row | Results |
| 4 | Not scored (simulated); linked from the scorecard's notes | Results ("simulated") and Discussion (study size needed) |

## References for the thresholds

- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.).
  Conventions r = 0.1 / 0.3 / 0.5.
- David, M. C. B., et al. (2025). *Brain Communications, 7*(4), fcaf236. d ≈ 0.46, from
  F(1,64) = 3.61, partial η² = 0.05.
- El Haj, M., et al. (2022). *EXCLI Journal, 21*, 307–316.
- Mathôt, S., et al. (2018). *Behavior Research Methods, 50*(1), 94–106. Subtractive baseline.
- Row thresholds (0.85 / 0.75, 85%, 0.70) come from the paper's Table 2.
