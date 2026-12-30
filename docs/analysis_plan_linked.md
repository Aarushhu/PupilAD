# Plan: a linked pupil + ability dataset

Written 29 Dec 2026, before the new relations below were computed.

## Rule for linking
One row = one real person, with only what was measured in that person. Nobody is matched to somebody
else, and nothing is filled in. Rows are joined across studies by shared columns, never by person.

## Pupil effort
`pupil_effort` = response in the harder condition minus the easier one, in the source's own unit.
`pupil_effort_z` = the same, in SDs from the healthy people of the same source and age group. Only this
column is compared across sources. It is blank for the MCI oddball, which has no healthy group.

## Who is left out
Locked test people of the project (ds003838, ds008302, n-back, both oddballs, Stroop, ADNI).

## Acceptance checks (known results the table must give back)
El Haj AUC 0.82; El Haj rise vs backward span +0.35 within groups; ds008302 +0.14 (84 people);
ds003838 +0.39 (32); LC activity -0.17 (44).

## Main test: does pupil effort go with memory score in the same person?
Partial Spearman within each source, then pooled: Fisher z, random effects, Hartung-Knapp 95% CI.
| Source | Pupil effort | Score | Adjusted for |
|---|---|---|---|
| El Haj | counting to backward span | backward span | group |
| ds003838 | memorize minus listen | recall at 13 digits | baseline pupil |
| ds008302 | response to 7 digits | memory span | baseline pupil |
| N-back | target minus non-target | d-prime | nothing |
"Related" only if the pooled interval excludes 0. **Not blind:** the first three were already known. Only
n-back is new.

## Secondary (Holm-corrected together)
El Haj rise vs MMSE, adjusted for group (slope already known to be unclear); oddball effort vs speed,
adjusted for age group; MCI oddball effort vs speed. Speed = minus the median reaction time.

## Changed after the first run (29 Dec 2026)
- **N-back score.** The first run used `acc_corrected`, which isn't repaired for key presses logged one trial
  late (typical d-prime 0.27). The authors' repaired `hit` and `fa` columns are used now. This was a data error
  found from impossible reaction times, but the first result had been seen: r = +0.11, pooled +0.20
  [-0.02, 0.40]. Nothing else in the main test changed.
- N-back reaction times were removed for the same reason, and its ages, which had come through empty, were fixed.

## ADNI added (29 Dec 2026, at Aarush's request; written before these numbers were computed)
The 2,390 ADNI development people join as their own rows. ADNI has no pupil data, so those columns stay blank.
The 598 locked people are left out. Tau is plasma p-tau217 drawn within a year of the task scores.
1. **Same-person links in ADNI:** MMSE and p-tau217 vs animals named, words recalled and backward span length.
   Partial Spearman adjusted for age, in everyone and in cognitively normal people alone. Descriptive.
2. **Is MMSE a fair bridge?** MMSE vs backward span length in El Haj and in ADNI (normal and dementia people
   with MMSE 20-30). Compared as Fisher z, difference with a 95% CI.
3. **What do the two datasets together allow for pupil vs tau?** Shared: MMSE, backward span, diagnosis. The
   correlation between pupil rise and tau is only bounded. Reported: the bounds, from normal scores, and the
   value if the pupil told us nothing beyond the shared scores. That value is an assumption, not a finding.

**Change made in point 3:** the bounds use linear regression on the measured values, not normal scores, because the
two datasets hold different mixes of people. Two smaller sets of shared scores were also tried, since only 66
ADNI people have MMSE, backward span and tau. All three are reported.
