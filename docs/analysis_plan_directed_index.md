# Analysis plan: an LC Effort Index with a direction

Written 29 Dec 2026, **before any result below was computed**. Committed with the code first.

## The goal every step serves

**Task battery -> pupil response -> LC Effort Index -> signs of LC and tau change -> flag possible
MCI or Alzheimer's for follow-up.** A screening signal, not a diagnosis and not a tau level.

## Why the index changes

The LC Effort Index measures how unusual a response is, in any direction. In the first simulation it
missed even a strong tau link. Published studies give a direction. Compared with healthy people, the
pupil response **rises less as the task gets harder** in:

| Group | Study | Overall response |
|---|---|---|
| Cognitively normal, higher plasma p-tau217 | Festa et al. (2026), doi:10.1002/alz.71363: r = -0.36, p = 0.034, n = 35 | about the same |
| Amnestic MCI | Granholm et al. (2017): d = +0.46, +0.30, +0.09 at low, middle, high load | larger |
| Multi-domain MCI | Granholm et al. (2017): d = +0.07, -0.46, -0.34 | smaller |

They disagree about the overall size and agree about the flatter rise. So the direction is a pure
**tilt**: more effort at the lowest load, less at the highest, no change on average.

## The directed index

The same 4 features, z-scores (z) and healthy covariance (S) as the LC Effort Index. With `t` the
change in z that a small tilt causes on the healthy group's own effort curve:

    directed index = t' S^-1 z / sqrt(t' S^-1 t)

- Positive = flatter than healthy people = the published MCI and high-tau pattern.
- It has a mean of 0 and an SD of 1 in the healthy reference.
- Nothing is learned from patients, tau values or scores. The old index is kept and reported.
- **Load slope** is the signed single feature reported next to it, and replaces average effort as the
  tau measure (approved 29 Dec).

## Tests

**1. Can the index pick up the tau link? (simulated)** Cognitively normal people, as in Festa: tau,
MMSE and age from the ADNI group summaries. A tau-related tilt is added so that log pTau217 and the
person's true load slope correlate at: 0 (none), -0.03 and -0.62 (the ends of the 95% CI of the
published r, Fisher z with n = 35), and -0.36 (published). 50, 100 and 200 people, 100 studies each.
Regression of each measure on log pTau217, adjusted for MMSE and age, two-sided p < .05.
- **Pass A (false alarms):** at 0, the directed index is "found" in 2.5-7.5% of the 300 studies.
- **Pass B (better than the old index):** at -0.36 and 200 people, the directed index finds the link
  more often than the old index in the same studies (exact McNemar p < .05).
- Reported: smallest tested size with 80% power. Festa's r is of a measured slope, so planting it on
  the true slope is cautious: our own measurement noise weakens it further.

**2. Does it flag simulated MCI? (row 6)** Real ds003838 recordings with Granholm's changes added, on
the same 50 draws of patients per profile as v1 and v2, plus the same 50 draws with no change. The directed
index is used as it is, larger = MCI, with no training. AUC on the same 32 development people.
- **Row 6 target:** median AUC >= 0.85. **Improvement over v1:** median paired gain >= 0.05.
- Load slope alone and the old index value are reported too.
- As in v1, the healthy reference is fitted on everyone in the draw, simulated patients included.
  That makes patients look less unusual, so the AUC is cautious.

**3. Does the tau link reach MCI and Alzheimer's? (simulated)** 200 people per study in ADNI's mix of
diagnoses, 100 studies. Each person's tilt depends **only on their tau**, at the published strength.
Report the AUC of the directed index for MCI vs normal and dementia vs normal, and the size of the
load-slope difference (d) next to the published pupil differences. The same with no link.
- This asks what Festa's link would imply **if it held at every stage**. It can't show that it does.
- Pass: with no link, both median AUCs are between 0.45 and 0.55.

**4. Is it steady? (row 3)** Split-half reliability of the directed index and load slope in the 41
ds003838 people: odd/even and 200 random splits, as for the old index. Target 0.70. Also the number
of trials needed to reach 0.70 (Spearman-Brown).

**5. Real patients.** El Haj et al. (2022), already scored on 27 Dec: the rise from the easiest to the
hardest task is smaller in mild AD, AUC 0.82 [0.68, 0.93]. It is the same idea (a flatter rise), so
it isn't scored again. New and exploratory: specificity at the paper's 85% sensitivity rule.

## Known before writing this (not blind)

- v2 scores for simulated MCI: low-load effort 0.65 (amnestic), load slope 0.56 and 0.52.
- Granholm's changes are a load-slope difference of only about d = -0.25 and -0.32 in our units, so
  a large AUC in test 2 isn't expected.
- By hand, Festa's link and ADNI's tau gaps imply about d = 0.30 for MCI and 0.77 for dementia.

No locked test people are scored. Any later change is a logged redesign.
