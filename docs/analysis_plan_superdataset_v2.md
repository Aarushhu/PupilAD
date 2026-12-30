# Plan: superdataset v2, adding Bachman and VETSA

Written 29 Dec 2026. No data file from either dataset had been opened, and nothing had been scored.

## Goal

A person does the full test and gets one result: **see a doctor, or no sign of concern today.** To train and
test that, pupil, task scores, APOE4 and diagnosis must come from the same people. The superdataset has no
such group with MCI. VETSA may be the first. A screening signal, not a diagnosis.

| | Bachman 2023 (OSF m46q8) | VETSA (NACDA / ICPSR 38836) |
|---|---|---|
| People | 57 younger (18-29), 56 older (65-85), all healthy | 918 men aged 56-66 with pupil data: 793 normal, 125 MCI |
| Pupil task | Spoken n-back: 0, 1, 2-back (3-back in younger people only) | Spoken digit span: 3, 6, 9 digits |
| Pupil data | Raw, both eyes, 120 Hz | 30 Hz when recorded. The public files probably hold averages, not raw traces |
| Also measured | MMSE in older people, digit span | Animal naming, word list, Trails, Stroop, digit span, APOE4; p-tau217 in 564 men about age 67 |
| What it adds | Healthy older people, and three runs per person | Pupil, task scores and MCI in the same people |
| Access | Open, CC BY 4.0 | Public files, plus a request form for the rest |

## Already known before this plan

- **Bachman et al. (2023), doi:10.1037/pag0000728:** the pupil is larger at higher load in both age groups.
  Handgrip exercise didn't change that response. **The response had poor reliability between runs.**
- **Granholm et al. (2017), doi:10.3233/JAD-161078:** compared with normal men, memory-type MCI had *larger*
  responses at 3 digits (d = 0.46) and 6 digits (d = 0.30). MCI in several areas had *smaller* ones at 6 digits (d = 0.46).
- An effect of d = 0.46 alone is an AUC of about 0.63. Neither analysis is blind.

## Before anything is downloaded

1. Aarush's sponsor approves each dataset, and says whether ISEF needs a form for it.
2. VETSA: Aarush reads and accepts the ICPSR terms himself. He looks up `pupil`, `MCI`, `APOE` and `tau` in the
   ICPSR variable list and records which are public, in the table below.
3. VETSA is treated like ADNI: this computer and the drive only. Never in git, a chat, Colab or an email.

| VETSA measure | Public? | Variable name |
|---|---|---|
| Pupil at 3, 6 and 9 digits, waves 2 and 3 | to check | |
| MCI group, waves 2 and 3 | to check | |
| APOE4 | to check | |
| p-tau217 | to check | |
| Twin pair number | to check | |

**Stop rule:** without the pupil values, the MCI group and the twin pair number, part B doesn't start. We ask VETSA for what is missing. **We don't
make our own MCI label** from the test scores.

## Rules for both

- One row is one real person. Nothing is matched, filled in or changed.
- 20% of the people in each dataset are locked before any scoring, and scored once at the end with the others. For
  Bachman the draw is balanced by age group; for VETSA by MCI group.
- **VETSA twins stay together.** A pair is always in the same fold, and on the same side of the lock. Confidence
  intervals resample pairs, not people.
- People already in the superdataset keep their folds. No locked person moves.
- v1 stays as it is: its scripts, checks and results aren't edited. v2 gets new scripts and a new folder.
- Same network settings, seeds and early stopping as `analysis_plan_superdataset.md`. No tuning.
- Every result is reported, whatever it shows. Changes go in `results/redesign_log.md`.

## Part A: Bachman

**First, checks without looking at pupil results:** the archive has 114 person folders but the paper reports
113 people, so find out why. Read the trial timing from the task files and write it here before scoring.
Leave out the people the authors excluded for not following the instructions, if the files name them.

- **Label:** 2-back = harder (1), 0-back = easier (0). Only non-target trials, so a key press can't explain it.
- **Baseline:** the last second of the 8 s rest before each block. A baseline before each digit would already
  hold the effect of the load.
- **Cleaning and features:** the shared cleaning, both eyes averaged, the same 10 features. A trial needs at least
  half of its samples. A person needs at least half of their trials and 5 of each kind.

| Test | Rule |
|---|---|
| **A1 (main).** Does load show in the pupil of healthy older people? AUC for sets of 5 trials, model for this task alone, older people | Works if the 95% interval is above 0.5. The goal is 0.80 |
| **A2.** Does a sixth task help the effort network? Mean AUC of the first five datasets, with and without Bachman, same people and folds | Keep Bachman in the network unless the mean falls by more than 0.005 |
| **A3.** Is one person's pupil effort (2-back minus 0-back) the same in each run? Correlation between single runs, and for the average of three | Steady enough at 0.70, the row 3 target. We expect it to fall short |

Checks: A1 again in the control group only (no handgrip), and in younger people. Older people also
become the healthy comparison group for n-back at that age.

## Part B: VETSA, wave 2

**Inputs:** pupil response at 3, 6 and 9 digits, starting pupil size, age, education, APOE4, animal naming, word
list, Trails and digit span. All three loads go in, because the two kinds of MCI move the pupil in opposite
directions. Sex is left out here: they are all men.

**Models:** logistic regression, and the flag network. The network is used only if it is better by 0.01 or more
and the 95% interval is above 0, the same rule as before.

| Test | Rule |
|---|---|
| **B1 (main).** MCI vs normal: all inputs **with** the pupil against the same inputs **without** it | **The pupil helps** if the AUC rises by at least 0.02 and the 95% interval is above 0 |
| **B2.** The pupil alone, and the pupil added to age, education and APOE4 only | Reported. The second has no test scores, so it isn't circular |
| **B3.** Men who were normal in wave 2: does the pupil help predict MCI in wave 3? | Same rule as B1. Only run with at least 30 new MCI cases |
| **B4.** Does a smaller rise from 3 to 6 digits go with higher p-tau217? Spearman, adjusted for age, waves as close together as possible | Linked if p < 0.05 in that direction. Only run if tau is available |
| **B5.** The ADNI flag (task scores, no pupil) scored on VETSA without retraining | Reported: does it carry over to new people? |

B2 to B5 are secondary. B2 and B3 are also given for memory-type MCI alone.

**Then the superdataset v2 flag** is trained on ADNI, El Haj and VETSA, which all have patients and healthy people.
Each score is compared with healthy people of the same study, because the tests differ: for example, VETSA's Trails
isn't the ADNI version. **Each study's AUC is reported on its own**, never one mixed number.

## What the results would mean

- **B1 passes:** the first evidence here that the pupil adds to task scores for MCI, in men aged 56-66.
- **B1 fails:** the final result rests on task scores and APOE4, and the pupil is reported as an effort measure.
  That is still a finding. The rule isn't loosened afterwards.
- **The final "see a doctor" cut-off isn't set here.** It needs its own plan, with the share of healthy people sent to
  a doctor by mistake.

## Limits known in advance

- **B1 may miss a small gain.** With about 100 MCI and 634 normal men after the lock, one AUC near 0.63 has a 95%
  interval of about ±0.06.
- VETSA's MCI label comes from the same kinds of tests as our inputs, so task scores look better than they are,
  and the pupil has less room to help.
- VETSA is all men, mostly White, and not old. It says nothing about women.
- VETSA's pupil test was a handheld device over one eye, not a webcam.
- If only averages are public, VETSA can't train the effort network or test our cleaning.
- Bachman has no patients. It can't show anything about MCI.

## Order of work

1. Approvals, and the VETSA variable table above.
2. Part A. It doesn't depend on VETSA.
3. Part B, once its data is here. Real variable names are added to this file and committed before scoring.
4. v2 build, checks and training.
5. The locked people of every dataset, once, when Aarush says the design is frozen.
