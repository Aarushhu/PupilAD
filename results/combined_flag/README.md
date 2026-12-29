# Simulated: would the pupil add to the task scores?

Rules and code (`25a8293`) were committed before scoring: [plan](../../docs/analysis_plan_combined_flag.md).
**No one here has both measures.** 2,390 real ADNI development people were given pupil values matched from
El Haj et al. (2022) or drawn from published effect sizes. The 598 locked people weren't used.

**Main result: no gain.** MCI vs normal, upgraded battery, published pupil change (d = 0.46), overlap
r = 0.35: AUC 0.800 without the pupil and 0.800 with it. The rule asked for +0.02. The control with an
uninformative pupil passed (gain 0.000).

## MCI vs normal, AUC with the pupil added (0.800 without)

| Pupil change in MCI | No overlap (r = 0) | r = 0.2 | r = 0.35 | r = 0.6 |
|---|---|---|---|---|
| None | 0.800 | 0.804 | 0.814 | 0.851 |
| Cautious, d = 0.23 | 0.803 | 0.800 | 0.803 | 0.827 |
| **Published, d = 0.46** | 0.815 | 0.804 | **0.800** | 0.807 |
| Hopeful, d = 0.92 | 0.854 | 0.833 | 0.820 | 0.804 |

- **Don't quote the r = 0.6 column as a benefit.** There, a pupil that doesn't differ in MCI at all reaches
  0.851. The model uses it to cancel ordinary person-to-person variation in the task score (a suppressor
  effect). It comes from the assumed correlation and isn't evidence about MCI.
- **The main setting sits near the point of zero gain**, which is where r is about the pupil's d divided by the
  task score's d (0.46 / 1.2 = 0.39). This was noticed after scoring. The r = 0.35 comes from 48 people and
  backward span only (interval 0.09 to 0.60), so the true gain could be somewhat above zero.
- At the published change with little overlap (r = 0 to 0.2), the gain is 0.004 to 0.014.
- With the current battery (no word list): 0.703 without; 0.733, 0.716 and 0.707 with, at r = 0, 0.2, 0.35.

## Matching pupils on MMSE

| | Without | With matched pupil | With MMSE itself |
|---|---|---|---|
| MCI vs normal, upgraded | 0.802 | 0.803 | 0.828 |
| Dementia vs normal, current battery | 0.881 | 0.907 | 0.991 |

- A pupil matched on MMSE only passes on a blurred copy of MMSE. Any gain is MMSE's, and MMSE is part of the
  diagnosis.
- 70% of the MCI people score 27 or more, inside El Haj's healthy range (27-30), so they mostly get healthy
  pupils.

## What it shows

The combined pipeline runs from inputs to a score. Whether the pupil helps with MCI depends on two unknown
numbers: how much it changes in MCI, and how much it overlaps with the task scores. Only people with both
measured can settle that. A screening signal, not a diagnosis.

Rerun: `pupilad combined-flag` (about 5 minutes; needs the ADNI and El Haj files).
