# Plan: patient pupil data and a simulated tau–pupil link

Agreed with Aarush on 27 Dec 2026. **Start here on either laptop.** See the status
column for what has been scored. Update the status column and push after each step.

## Why

No open dataset we found has pupil recordings and tau from the same people. So:
- real public data shows the pupil pipeline works, including on patients;
- a simulation built from real data shows the full tau + pupil pipeline runs, and how many people
  a real study would need.

**What we can't claim:** that the pupil measure tracks tau. That needs both measured in the same
people.

## New datasets

Full descriptions, citations and draft paper text: [`datasets.md`](datasets.md).

| | Mild Alzheimer's, digit span | MCI, visual oddball |
|---|---|---|
| Source | EXCLI Journal 2021-4568, doi:10.17179/excli2021-4568, supplement `2021-4568.a1.xlsx` | Zenodo, doi:10.5281/zenodo.23160276 (CC BY 4.0) |
| People | 24 mild AD, 24 healthy older adults | 67 with MCI, no healthy group |
| Contents | One row per person: group, MMSE, forward and backward span, mean pupil size (mm) for counting, forward, backward | Raw samples at 33 Hz (Tobii 5L), 7,970 trials (up to 119 per person), 20% targets, only the last 0.2 s of each baseline; also a preprocessed file |
| MD5 | `85c79bc978c8af1b99f736ea77c90401` | raw: `e9f4275bc4714ef227bd8746a3d1a477` |
| Limits | No raw traces, so the LC Effort Index can't run. Patients were tested in a clinic and controls at a university. The group gap is far larger than in most studies | No tau, diagnosis detail, age or test scores |

Keep the files in `data/` (ignored by git). Also requested later, with the adult sponsor: the
Imperial College London Alzheimer's data (David et al. 2025, doi:10.1093/braincomms/fcaf236),
which needs a material transfer agreement.

## Steps

| # | Step | Where | Status |
|---|---|---|---|
| 0 | Adult sponsor confirms the two public patient datasets are OK under the ISEF paperwork | Aarush | **done 27 Dec:** both datasets OK'd; use of the ADNI data also confirmed as approved |
| 1 | Write the analysis plan: measures, tests and pass/fail rules for steps 2–4. Commit it before scoring | either | **written 27 Dec, corrected the same day before any scoring:** [`analysis_plan_tau_pupil.md`](analysis_plan_tau_pupil.md); approved by Aarush 27 Dec |
| 2 | AD pilot: does the pupil's rise from counting to digit span separate AD from healthy? Report AUC with a CI, the clinic/university problem, and MMSE or span alone for comparison | either | **done 27 Dec: partly met**, AUC 0.82 [0.68, 0.93]; [results](../results/patient_pilot_ad/) |
| 3 | MCI recordings: run the project's cleaning on the raw samples. Check trials kept, and that targets widen the pupil more than distractors. Don't train MCI vs healthy across datasets, because the device and task differ | either | **done 27 Dec: both tests passed**, d_z 1.14, r = 0.92 with the authors; [results](../results/mci_oddball/) |
| 4 | Tau + pupil simulation (below) | tau side needs `data/adni/` | **done 27 Dec: all checks passed**; 100 people for a medium link, 800 for a weak one. The LC Effort Index misses the link, signed effort finds it; [results](../results/tau_pupil_sim/) |
| 5 | Update the scorecard, redesign log and README | either | **done 27 Dec** |

## Step 4: the simulation

1. **Tau side (ADNI):** how plasma pTau217 varies with diagnosis, MMSE and age. Commit group
   summaries only, so the other laptop can run the rest without ADNI files.
2. **Pupil side:** how pupil responses vary with diagnosis and MMSE, from the pupil datasets.
3. **Made-up people:** draw a diagnosis and MMSE, then tau from 1 and a pupil response from 2.
   ADNI and the AD pupil dataset share diagnosis, MMSE and digit span.
4. **The link is assumed, not measured.** Separate datasets can't show how strongly tau and pupil
   go together within a person. Test a range: none, weak, medium and strong.
5. **Run the pipeline without the answers.** Report how often it finds the link at each strength
   and sample size. With no link it must find nothing beyond the usual 5% false alarms.

Label every figure and table from this step "simulated".

## Rules

- Plan first, then score. No changes to cut-offs after seeing results; log any redesign.
- Use the wording "screening signal, not a diagnosis".
- Never commit ADNI files or person-level patient data.

## Also open

- **Locked ds003838 people: pinned 27 Dec** in `src/pupilad/ds003838/locked_test_people.json`. All
  9 are in the 41-person LC Effort Index reference, so the locked test covers rows 4 and 7 only.
  See the [redesign log](../results/redesign_log.md).
- **Measure for tau: decided 28 Dec.** A tau analysis uses average effort, which has a direction.
  The LC Effort Index stays the screening score. See the [redesign log](../results/redesign_log.md).
- **Row 2** (trials kept) and **row 3** (index reliability): waiting on Aarush's decisions.
- **ADNI Stage 2 v2** ([plan](../results/stage2_adni/v2_plan.md)), after the steps above. Aarush
  approved changes A and B on 27 Dec. Change C and the row 11 wording are not decided. v2 hasn't
  been run.
