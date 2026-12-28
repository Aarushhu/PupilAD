# MCI recordings: does our cleaning work on patients?

Step 3 of the [analysis plan](../../docs/analysis_plan_tau_pupil.md). The rules and code (`023568e`)
were committed before scoring. Data: 67 people with MCI, visual oddball, 33 Hz (Martinez-Flores,
2026, doi:10.5281/zenodo.23160276).

**Result: both primary tests passed.**

![Responses](responses.png)

| Primary test | Result | Pass rule | |
|---|---|---|---|
| Targets widen the pupil more than distractors | +0.076 mm [0.060, 0.094], d_z = 1.14 [0.88, 1.52], p < 0.0001; 91% of people | p < .05, above 0 | ✅ |
| Our per-person results match the authors' cleaned file | r = 0.92 [0.87, 0.96] | r ≥ 0.90 | ✅ |

## Reported, not pass/fail

| | Ours | Authors' file | Project bar |
|---|---|---|---|
| Trials kept, all 67 people | 75.0% | 75.1% | 85% (row 2) |
| Trials kept, the 54 included people | 85.5% | | 85% (row 2) |
| Split-half reliability (odd/even, Spearman-Brown) | 0.84 | 0.84 | 0.70 (row 3) |

- **13 of 67 people were left out**, under the rule fixed in advance (at least half of their trials
  kept, and 5 or more of each type). The authors kept some trials from all 67.
- The reliability is for the target-distractor difference, **not the LC Effort Index**.
- This is real 33 Hz data, close to a webcam's rate, but from a research eye tracker.

## Sensitivity checks

| Version | People | Target - distractor | r with authors |
|---|---|---|---|
| Main | 54 | +0.076 mm, d_z 1.14 | 0.92 |
| Eyes shifted to a common size before averaging | 54 | +0.079 mm, d_z 1.19 | 0.94 |
| No 1.5-9 mm size limit | 58 | +0.077 mm, d_z 1.16 | **0.81, below 0.90** |

The target effect holds in all three. The agreement depends on the size limit: without it, 4 more
people are included and r falls below the bar. Even in the main version, the lower end of the CI
(0.87) is under 0.90.

## What this can't show

- MCI vs healthy: there is no healthy group.
- Anything about tau, age or test scores: they aren't in the file.
- The baseline is only 0.2 s, shorter than in our other datasets.

Rerun: `pupilad mci-oddball --input <folder>`, then `python -m pupilad.mci_oddball_figure`.
