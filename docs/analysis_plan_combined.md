# Analysis plan: five datasets, one model

Written 28 Dec 2026, before any combined score was computed.

## Why

The digit span model is tested on 9 people, which is too few for a steady AUC curve. This analysis
trains and tests one model on about 390 people from five public datasets, split 80/20 by person.

## Question

**From the pupil alone, can one model tell a trial that needs more mental effort or attention from
an easier one, in people it has never seen?**

This is wider than the digit span question (memorize vs listen). It isn't an Alzheimer's test. The
five tasks don't measure exactly the same thing, so each task's own AUC is always reported.

| Dataset | Harder / attention trial (1) | Easier trial (0) | Time used | Baseline |
|---|---|---|---|---|
| Digit span (ds003838) | memorize | listen | whole digit list (10-26 s) | 3 s before |
| N-back (OSF eacu5) | 2-back target | non-target | 0-2 s after the digit | last 0.2 s before |
| Auditory oddball (OSF xbcr5), active runs | either rare tone | standard tone | 0-2 s after the tone | 0.5 s before |
| Visual oddball, MCI (Zenodo 23160276) | red target | distractor | 0-2 s after the picture | 0.2 s before |
| Stroop (OSF fxgkd), single item | incongruent word | row of Xs | 0-2 s after the item | first 0.2 s of the item |

The Stroop files have no recording before the item. The first 0.2 s stands in for it, because the
pupil needs about 0.2 s to start reacting (Mathot et al., 2018).

## Cleaning and who is included

- The shared cleaning (`clean_signal`) with no changes. Millimetre data also use the 1.5-9 mm limits.
- N-back: average of the two eyes, as for the MCI data. The label is `trial_type_corrected`.
- Digit span and MCI: the people and trials already included in their own analyses.
- N-back, oddball and Stroop: a trial is kept if at least half of its baseline and half of its
  window were valid before filling. Oddball trials with a shock in the window are dropped.
- A person is kept with at least half of their trials kept and at least 5 of each kind. In the
  N-back, at least 100 kept trials (its authors' rule) is also enough.

**Changed on 28 Dec before any score was computed.** The first version used the N-back right eye and
the "half of their trials" rule. It kept 72 people; the authors kept 143. Their low-cost tracker
often loses one eye, so both eyes and the authors' 100-trial rule are used. The choice was made
from the amount of valid recording only, without looking at labels or pupil responses.

## Features (10)

The time window is cut into five equal parts, so a 2 s and a 26 s trial can be compared. Features
of the baseline-corrected pupil: mean of each fifth, peak, trough, time of the peak (share of the
window), spread (SD) and slope over the window.

- Each feature is standardised **within each person** using all their trials, without the labels.
  This removes the different units (mm and tracker units) and different pupil sizes. It also means
  the model needs several trials from a person before it can score one.
- A missing value becomes 0, the person's own average.
- Left out: baseline size, data quality, behaviour, and the name of the dataset. The first two
  could give away the recording and not the effort.

## Split

- 20% of the people of each dataset are the test group (young and older oddball adults separately).
- The 9 locked digit span people stay in the test group. Nobody moves from test to training.
- The draw is fixed by a seed. The repo keeps the counts and a checksum, not the list of people.

## Model and scores

Logistic regression, the project's default. Every dataset has the same total weight, every person
the same weight within a dataset, and both kinds of trial the same weight within a person.

1. **Main score:** the mean of the five datasets' own AUCs, on the training people, by five-fold
   cross-validation grouped by person. A model that only recognises the dataset gets 0.5.
2. The AUC curve of each dataset, and one overall curve with the datasets and trial kinds weighted
   equally.
3. Single trials, and sets of 3, 5 and 10 trials of the same person and kind (average score).
   Sets of 5 are compared with the row 4 target.
4. 95% confidence intervals from 1,000 resamples of people within each dataset. Chance level from
   200 shuffles of the labels within each person.

**Works on real data:** single-trial main score above chance (p < 0.05).
**Good enough on its own:** main score of at least 0.80 for sets of 5 trials.

Secondary: a model trained on each dataset alone, and a model trained on the other four datasets.
These show whether pooling helps or hurts, digit span above all.

## The test group

It is scored **once**, with the frozen model, after the final version is frozen, with rows 4 and 7.
Until then only training people are scored. The same main score and sets are reported.

## Simulated check

500 made-up people (400 training, 100 test) go through the same features, split, model and scoring,
once with a planted response and once with none. It checks the code: planted must be found and "none"
must land near 0.5. **It is not evidence about real people** and is always labelled simulated.

## Known limits

- **Stroop:** the two kinds of item were recorded separately and look different (words vs Xs), so
  its AUC can include order and brightness effects. The shuffle test can't rule those out.
- **Oddball and MCI:** a rare item is a surprise or a target, not a longer memory load.
- The group effects of digit span, oddball, MCI and Stroop were already known here. Only the N-back
  effect hadn't been looked at with this pipeline, but its authors' result is published.
- The test people of the oddball, MCI and Stroop data were part of those earlier group results.
