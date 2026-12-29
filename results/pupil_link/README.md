# From the pupil to cognition and the LC

Rules were written before scoring: [`analysis_plan_pupil_link.md`](../../docs/analysis_plan_pupil_link.md).

![The chain](chain.png)

**Pupil and memory: partly shown.** The main test found no clear relation. Two smaller datasets
found one, in the same direction: a bigger pupil response went with better memory.

**Pupil and LC: not shown.** 44 people, no clear relation.

**Pupil and tau: not tested here.** No open data has both in the same people.

## Test 1: pupil response and memory

| Dataset | People | Correlation [95% CI] | p | |
|---|---|---|---|---|
| **ds008302, main test:** response to 7 digits vs memory span | 84 | +0.14 [-0.10, 0.36] | 0.21 | no clear relation |
| ds003838: average effort (memorize minus listen) vs recall at 13 digits | 32 | +0.39 [0.05, 0.66] | 0.030 (Holm) | related |
| El Haj: rise from counting to backward span vs backward span, within groups | 48 | +0.35 [0.09, 0.60] | 0.030 (Holm) | related |

- The main test's checks agree with it: +0.12 without adjustment, +0.16 adjusted for time in the
  session. Its pupil measure is reliable (odd/even 0.91), so noise in the pupil isn't the reason.
- **A possible explanation, not tested:** the two datasets with a relation compare a hard task with
  an easy one in the same person. ds008302 has no easy task.
- **These are small samples.** Both intervals come close to zero, and the main test didn't confirm
  them. Don't present this as proven.
- Exploratory: in El Haj the relation was +0.49 in the 24 patients and +0.34 in the 24 healthy
  people (not clear on its own, p = 0.10).

## Test 2: pupil and LC activity (pilot)

| Test | People | Correlation [95% CI] | p (Holm) |
|---|---|---|---|
| Overall: LC activity vs pupil response | 44 | -0.17 [-0.48, 0.17] | 0.55 |
| Arousal: shock tone minus safe tone | 44 | -0.13 [-0.42, 0.18] | 0.55 |

- Only a correlation of about 0.42 or more was likely to be found, so this doesn't rule out a link.
- fMRI of the LC is imprecise: it is about 2 mm wide.
- **The LC scans couldn't be used.** Our automatic contrast had the right group averages (older
  0.189, younger 0.148; published 0.181 and 0.153), but two scans of the same person didn't agree
  (ICC 0.06 [-0.37, 0.42], 14 people). See `lc_scan_check.json`.

## What this doesn't show

- That the pupil tracks tau, or decline over time. Everyone was measured once.
- A pupil-to-tau score. The links come from different people and can't be multiplied together.
- Anything about the LC Effort Index. These tests use the pupil response itself.

## Run it again

```
pupilad pupil-link extract --tables <folder outside git> --lists <ds008302 folder>
pupilad pupil-link test --tables <same> --digit-span <csv> --patients <xlsx> --lc <xlsx>
pupilad lc-scan --input <ds001242 folder>     # needs SimpleITK
pupilad chain-figure
```
