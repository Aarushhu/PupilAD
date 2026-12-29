# One model on five real datasets

**Question:** from the pupil alone, can one model tell harder from easier trials in people it has
never seen? Rules were written before scoring: [`analysis_plan_combined.md`](../../docs/analysis_plan_combined.md).

**Answer:** yes, clearly better than chance, but not well enough to stand on its own. The mean AUC
is 0.63 for one trial and **0.71 [0.69, 0.74] for the average of 5 trials**. The goal was 0.80.

![AUC curves](auc_curves.png)

378 people passed quality control: **300 for training, 78 for testing**. These scores are from
five-fold cross-validation on the 300. **The 78 test people haven't been scored.** They will be
scored once, after the final version is frozen.

| Dataset | Train / test people | AUC, 1 trial | AUC, 5 trials [95% CI] | 5 trials, trained on that dataset alone | 5 trials, trained on the other four |
|---|---|---|---|---|---|
| Digit span | 32 / 9 | 0.67 | 0.82 [0.77, 0.87] | 0.88 | 0.76 |
| N-back | 101 / 26 | 0.55 | 0.60 [0.57, 0.64] | 0.61 | 0.60 |
| Auditory oddball | 93 / 24 | 0.60 | 0.70 [0.66, 0.74] | 0.76 | 0.66 |
| Visual oddball (MCI) | 43 / 11 | 0.77 | 0.88 [0.82, 0.93] | 0.89 | 0.85 |
| Stroop | 31 / 8 | 0.53 | 0.57 [0.48, 0.64] | 0.69 | 0.54 |
| **Mean of the five** | **300 / 78** | **0.63 [0.61, 0.64]** | **0.71 [0.69, 0.74]** | | |

With shuffled labels the mean AUC is 0.50 (95% range 0.48 to 0.52 for 5 trials), p = 0.005, the
smallest value 200 shuffles can give.

## What it means

- **The pipeline works on real data** from five labs with four kinds of eye tracker.
- **The effort signal carries over.** A model that never saw digit span still gets 0.76 on it.
- **Pooling doesn't beat a model made for one task.** For every dataset, its own model did as well
  or better. The tasks move the pupil in different ways, so one model is a compromise.
- **Stroop isn't distinguishable from chance** in the shared model: its interval includes 0.5.
- **It isn't an Alzheimer's test.** It compares trials, not people.

The digit span score of 0.88 used this analysis's features and training. The row 4 result stays
0.831: switching to 0.88 after seeing it would be picking the better number.

## Simulated check

500 **made-up** people (400 / 100) went through the same code. With a planted response the test AUC
for 5 trials was 0.91; with nothing planted it was close to 0.5
([`simulated_check.json`](simulated_check.json)). This checks the code and says nothing about people.

## Limits

- Stroop's two kinds of item were recorded separately and look different, so order and brightness
  can affect its AUC.
- In both oddball tasks "harder" means a rare or target item, not a longer memory load.
- The N-back tracker lost the eyes often: 127 of 164 people were usable.
- The model needs several trials from a person, because it compares each trial with their average.

## Run it again

```
pupilad combined-extract --dataset nback --input <raw folder> --output <folder outside git>
pupilad combined-score --input <that folder> --jobs 4
pupilad combined-figure
```

Repeat the first command for each dataset. `--run-test` scores the locked people: use it once.
