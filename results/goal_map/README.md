# From the task battery to the goal

![Goal map](goal_map.png)

| Stage | What is measured | What is detected | Result | Outcome | Rows | Rests on |
|---|---|---|---|---|---|---|
| 1. Task battery | Pupil during digit span, Stroop, oddball | Known effects of a harder task | 3 of 3 datasets; 78.8% of trials kept | The tasks work; data loss is too high | 1 met, 2 short | real data |
| 2. Pupil response | Widening in mm, trial by trial | Mental effort | AUC 0.83; +0.12 over peak size; same at 30 Hz | The pipeline measures effort | 4, 7, 8, 9 met | real data |
| 3. LC Effort Index | 4 features against healthy people | A pupil that rises less with load | 0.62 / 0.48 steadiness, target 0.70 | Works for groups, not steady enough for one person | 5 met at d = 3, 3 short | real + simulated |
| 4. LC and tau link | Index against tau | Higher tau, flatter rise | Published r = -0.36; found in 92% of simulated studies of 200 people. No clear link with LC activity in our 44 people | The index can follow a link of that size | none | published + simulated |
| 5. Flag | Index or pupil rise, patients vs healthy | Possible MCI or AD | Real mild AD 0.82; simulated MCI 0.60 / 0.56 | Promising for AD, weak for MCI | 6 short | real pilot + simulated |
| After the flag | ADNI treatment groups | Who may benefit | 1 of 3 checks met | Method works, too few people | 12 met; 10, 11 short | real ADNI |

**7 of 12 rows met**, unchanged.

| Task | In the battery | What is measured | What is detected | Result | Rows |
|---|---|---|---|---|---|
| Digit span | yes | pupil at 5, 9, 13 digits | effort and its rise with load | 0.83; mild AD 0.82 (forward and backward span) | 1, 3-9 |
| N-back | yes | pupil, easier vs harder | harder trials | 0.60 [0.57, 0.64] | 4, extra |
| Stroop | yes | pupil, clashing vs neutral | effort of ignoring the word | 9 of 9 effects; shared model 0.57, not clear | 1 |
| Semantic fluency | yes | recorded, not scored | - | no public pupil data scored | - |
| Oddball | no | pupil jump to a rare item | response to surprise | 3 of 3 effects; 54 of 67 real MCI | 1, 6 |

The stages use different people. Nobody yet has both our score and a tau test.
