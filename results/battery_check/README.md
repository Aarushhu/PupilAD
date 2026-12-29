# Does the task battery now lead to a score?

The chain **recording -> pupil trace -> LC Effort Index** now runs from start to finish. Before
29 Dec 2026 it couldn't: the battery's digit span used 3-9 digits with no "just watch" lists, and the
index compares memorizing with listening at 5, 9 and 13 digits.

**Added:** a Number Memory task in `scripts/run_task_battery.py`, and `pupilad battery-score`.
All numbers below are in [`summary.json`](summary.json).

## 1. Is the scoring right? Yes

Real recordings of the 41 healthy ds003838 people were cut to 30 Hz, turned into the files a
battery session makes, and scored with the new command.

| Compared with the ds003838 pipeline | |
|---|---|
| People scored | 41 of 41 |
| Response to each list | r = 0.9996, median difference 0.003 mm |
| LC Effort Index | r = 0.98 |
| Directed index | r = 0.97 |
| Load slope | r = 0.97 |
| Average effort | r = 0.99 |

The battery keeps 128 more lists (5,353 vs 5,225), mainly because the 2.3 mm smallest-baseline rule
was chosen for ds003838 only and isn't used here.

## 2. Is one session enough to judge a person? No

Random subsets of the same healthy people's lists, 40 draws each:

| Lists per condition and load | Total lists | Healthy people wrongly flagged: index / directed | Same person, two sessions: directed, r |
|---|---|---|---|
| 2 | 12 | 15% / 3% | 0.08 |
| 3 | 18 | 10% / 3% | 0.10 |
| **4 (default)** | **24** | **8% / 4%** | **0.21** |
| 6 | 36 | 6% / 4% | 0.17 |

5% is the planned rate. **Scores from two short sessions of the same person barely agree**, so one
session shows that the pipeline runs. It isn't a result about that person. This is the row 3
problem (needs 0.70), and it is bigger with fewer lists.

## What this doesn't test

- **The live camera.** The battery was run in PsychoPy with the camera off (digit timing within
  1 ms). Turning video into a pupil trace has its own tests. No full session has been recorded yet.
- **Webcam accuracy.** The recordings come from a research eye tracker, and the pixel scale was made up.
  A webcam can mistake a dark iris for the pupil.
- **Digits on a screen.** The healthy group heard the digits. Reading them may change the pupil.
- **Older people.** The healthy group is 18-25.
- No rubric row changes. The locked test wasn't run: the 9 locked people are part of the index's
  healthy group, as in rows 1-3, and only group results are given here.

## Choices made before any battery session was scored

- A list is dropped if over 30% of it is missing (same as ds003838) or a gap between digits is more
  than 0.2 s from 2 s. The first version of this rule added up delays over a list and dropped almost
  all real recordings, because ds003838 ran at 2.03 s per digit. It was changed to a rule per gap.
- No index unless every condition and load has at least 2 usable lists.

Rerun: `pupilad battery-check` (needs the ds003838 recordings; about 2 minutes).
