# Pilot on real patients: mild Alzheimer's vs healthy

Step 2 of the [analysis plan](../../docs/analysis_plan_tau_pupil.md). The rules (`0256d5c`) and the
code (`3f67ba2`) were committed before the real data were scored.

**Result: partly met.** The pupil's rise from counting to backward digit span separates 24 people
with mild Alzheimer's (AD) from 24 healthy older adults with **AUC 0.82 [0.68, 0.93]**. The target
is 0.85; 0.75 to 0.84 counts as partly met.

![Pilot](pilot.png)

| Measure (smaller = AD) | AD, mean (SD) | Healthy, mean (SD) | AUC [95% CI] | p |
|---|---|---|---|---|
| **Rise, counting to backward, mm (primary)** | 0.45 (0.50) | 1.27 (0.75) | **0.82 [0.68, 0.93]** | 0.0002 |
| Same rise, % of counting | 32 (37) | 73 (51) | 0.74 [0.60, 0.88] | 0.004 |
| Rise, counting to forward, mm | 0.31 (0.52) | 0.77 (0.76) | 0.73 [0.57, 0.87] | 0.007 |
| Counting size alone, mm | 1.67 (0.33) | 2.09 (0.62) | 0.71 [0.55, 0.84] | 0.015 |
| Backward span score | 3.5 (0.8) | 4.5 (0.6) | 0.81 [0.69, 0.91] | 0.0001 |
| MMSE | 22.6 (1.8) | 27.9 (0.9) | 1.00 | < 0.0001 |

Cohen's d for the primary measure is -1.30 [-2.06, -0.71].

## The setting problem

Patients were tested in a clinic and controls at a university. Neither pre-registered warning was
triggered, but the problem isn't ruled out:
- Counting size alone (0.71) separates the groups less well than the rise (0.82). It still
  separates them, so the groups already differ before any memory effort.
- The percentage rise scores 0.07 lower than the mm rise. The warning level was 0.10.

## Exploratory (leave-one-out, not part of the verdict)

| Model | AUC [95% CI] |
|---|---|
| Backward span score | 0.69 [0.52, 0.84] |
| Backward span score + rise | 0.83 [0.72, 0.93] |
| Rise + counting size | 0.97 [0.93, 1.00] |

- **Don't quote the 0.97 as the result.** It mostly reflects pupil size during backward span
  (AUC 0.98 alone), which is the kind of measure lighting and setting affect most.
- MMSE is perfect because it was part of the diagnosis, so it isn't a fair comparison.
- The span score is 0.81 when used directly and 0.69 in the leave-one-out model. The second is
  lower because scores from different folds are pooled in a small sample.

## For step 4

With group held fixed, the rise is not clearly related to MMSE: -0.03 mm per point
[-0.17, +0.10]. The simulation runs with this slope and with 0, as planned.

## Limits

- 48 people, one centre, one row per person. No raw traces, so this tests the effort contrast and
  **not the LC Effort Index**.
- The gap (d = 1.3) is much larger than in David et al. (2025), d = 0.46. Expect less elsewhere.
- This doesn't replace rubric row 6, which is still not met.

Rerun: `pupilad patient-pilot --input <2021-4568.a1.xlsx>`, then `python -m pupilad.patient_pilot_figure`.

After the code commit, only the AUC formula was changed, for speed. It was tested to equal
scikit-learn's, and no result had been seen (the first run timed out without output).
