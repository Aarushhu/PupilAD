# LC Effort Index with a direction

**Goal:** task battery -> pupil response -> LC Effort Index -> signs of LC and tau change -> flag
possible MCI or Alzheimer's for follow-up. A screening signal, not a diagnosis.

Rules and code (`395b846`) were committed before scoring:
[analysis plan](../../docs/analysis_plan_directed_index.md). Whole picture:
[`goal_map/`](../goal_map/).

**In short:** with a direction, the index can follow a tau link of the published size, which the old
index couldn't. It isn't steadier, and it is still a weak signal for MCI.

**What changed:** same 4 features and same healthy reference. The new score is positive when the
pupil rises *less* than usual as the task gets harder, the pattern published for higher tau
(Festa et al., 2026) and MCI (Granholm et al., 2017). Nothing was learned from patients.

## 1. Can it pick up the tau link? (simulated people)

Share of 100 simulated studies that find the link:

| Link between tau and load slope | People | New index | Load slope alone | Old index | Average effort |
|---|---|---|---|---|---|
| None | 200 | 6% | 6% | 6% | 4% |
| -0.03 (weak end of the published range) | 200 | 2% | 2% | 2% | 6% |
| **-0.36 (published)** | 50 | 34% | 44% | 6% | 0% |
| **-0.36 (published)** | 100 | 71% | 87% | 4% | 2% |
| **-0.36 (published)** | 200 | **92%** | 99% | 12% | 3% |
| -0.62 (strong end) | 200 | 100% | 100% | 26% | 3% |

- **False alarms: pass.** 5.0% over 300 studies with no link. (Load slope alone: 7.7%.)
- **Better than the old index: pass.** Only the new index found the link in 81 of 100 studies; only
  the old one in 1 (p < .001).
- Smallest tested study with 80% power: 200 people (new index), 100 (load slope alone).
- **If the true link is at the weak end, none of these measures would find it.** The published range is wide
  because it rests on 35 people. That study used visual search, not our tasks.

## 2. Does it flag simulated MCI? (row 6, real recordings with the MCI change added)

Median AUC of 50 draws, 32 development people:

| Type of MCI | New index | Same draws, no change | Added by the MCI change | v1 | Target |
|---|---|---|---|---|---|
| Amnestic | 0.60 | 0.54 | +0.07 | 0.56 | 0.85 |
| Multi-domain | 0.56 | 0.52 | +0.05 | 0.58 | 0.85 |

- **Row 6 is still short.**
- The gain over v1 passes the 0.05 rule for amnestic MCI (+0.051) and not for multi-domain (+0.027).
  This isn't clear evidence of improvement: v1 gained more from the MCI change itself (+0.12, +0.09).
- The changes published for MCI are small, so one digit span score can't reach 0.85.

## 3. Would the tau link alone reach MCI and Alzheimer's? (simulated people)

| Median AUC, 200 people | New index | Load slope alone | Old index | New index, no link |
|---|---|---|---|---|
| MCI vs normal | 0.56 | 0.56 | 0.53 | 0.49 |
| Dementia vs normal | 0.65 | 0.68 | 0.57 | 0.51 |

The signal grows from normal to MCI to dementia, but it is weak for MCI. This **assumes** the link
seen in normal people holds at every stage. The no-link check passed.

## 4. Is it steady? (row 3, 41 real people)

| | Odd/even | Median of 200 random splits | Trials needed for 0.70 |
|---|---|---|---|
| New index | 0.62 | 0.48 | about 2.5 times as many |
| Load slope | 0.59 | 0.47 | about 2.6 times |
| Old index | 0.64 | 0.45 | about 2.9 times |
| Average effort | 0.57 | 0.65 | about 1.3 times |

**Row 3 is still short.** The trial estimate uses the random-split value.

## 5. Real patients (El Haj et al., 2022: 24 mild AD, 24 healthy)

The pupil's rise separates them with AUC 0.82 [0.68, 0.93] (scored 27 Dec). A cut-off that flags 88%
of patients clears 58% of healthy people. The cut-off was picked on the same people, so expect less
on new ones. Clinic vs university testing may explain part of it. This is the pupil's rise, not the
index, which needs raw recordings.

## Change after the first run

The plan asks for a no-change control on the same draws. The first run used different draws (median
0.54), so the paired control above was added and the test rerun. No other result changed.

## Run it again

```
pupilad directed-index tau|chain|mci|reliability|patients
pupilad goal-map
```
