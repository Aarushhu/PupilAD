# Plan: does adding the pupil to the task scores help, in theory?

Written 29 Dec 2026, before any combined score was computed. The group averages of both datasets, the
task score results in ADNI and the El Haj pilot results had already been seen.

**This is a simulated prototype.** No person in it has both measures. ADNI people are real, with real task
scores and diagnoses. Their pupil value is matched from someone else or drawn from published numbers.
It answers "if the pupil behaves as published, how much would it add?" It can't show that it does.

## People and base model

The 2,390 ADNI development people of `analysis_plan_battery_screen.md`. The 598 locked people aren't used.
Base models: the current battery and the upgraded battery (with the word list), as defined there. The
combined model is the same logistic regression with one more input, the pupil value. Five-fold
cross-validation by person, 40 draws per setting.

## Arm 1: matched pupils

Each ADNI person gets the real pupil rise (counting to backward span) of an El Haj person, picked at random
from the 5 with the closest MMSE. Diagnosis isn't used. The 48 El Haj people are resampled in each draw.
**Compared with adding MMSE itself**, because a pupil matched on MMSE can only carry MMSE's information.

## Arm 2: published pupil changes

A pupil value is drawn for each person, shifted by d standard deviations in patients.

| Setting | MCI | Dementia |
|---|---|---|
| No information (control) | 0 | 0 |
| Cautious | 0.23 (half) | 0.46 (David 2025) |
| **Published** | **0.46** (Granholm 2017, amnestic MCI) | 0.46 |
| Hopeful | 0.92 (double) | 1.30 (El Haj pilot) |

Overlap with the task scores: within each diagnosis, the pupil value is correlated with the base model's
score at r = 0, 0.2, **0.35** (pupil rise vs backward span in El Haj) or 0.6.

## Main result and rule

MCI vs normal, upgraded battery, published change, r = 0.35. Reported: AUC with and without the pupil and
the gain, median and middle 95% of draws.
- **Helps in theory:** median gain of at least 0.02 and above 0 in at least 95% of draws.
- **Control:** the median gain with no information (d = 0, r = 0) must be within 0.005 of zero.

Every setting is reported, whatever it shows. The middle 95% covers the random draws only, not the
uncertainty in the published numbers.

## Limits known in advance

- The size of the gain follows from the assumed d and r. That is the point of showing the whole grid.
- At r = 0 any real signal must help, so r = 0 is the best case for low overlap, not a finding.
- In Granholm 2017 amnestic MCI had *larger* responses and multi-domain MCI smaller ones. One shift for all
  MCI is therefore generous.
- One short session is a noisy measure, so the cautious row may be closer to a webcam.
- El Haj tested patients and healthy people in different places.
- A screening signal, not a diagnosis.
