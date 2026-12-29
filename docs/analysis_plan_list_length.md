# Analysis plan: longer vs shorter digit lists (ds008302)

Written 28 Dec 2026, before any pupil result was computed on this dataset. Only the recording
quality of 8 people and the order of the list lengths had been looked at.

## Why

Our digit span result compares memorizing with only listening, in 41 people. This public dataset has
122 people with pupil recordings doing a digit span task. It has **no listening condition**, so it
can't repeat that test and can't give an LC Effort Index. It can answer a harder question.

## Question

**From the pupil alone, can a model tell a longer digit list from one that is one digit shorter, in
people it has never seen?**

This is about mental effort in healthy young adults. It isn't an Alzheimer's test. A difference of
one digit is small, so a low AUC is expected.

## Data

Pavlov et al., OpenNeuro ds008302 (CC0). Healthy adults aged 18-32. Digits are shown every 2 s and
typed back in order. Lists come in blocks of 10 of the same length. After a block with 7 or more
correct lists the next is one digit longer; otherwise it is one digit shorter. Pupil Labs Core,
120 Hz, both eyes, mm.

## A fair comparison

List length often rises during the session, so "long vs short" over the whole session would partly
measure time and tiredness. Instead:

- Only **neighbouring blocks** that differ by one digit are compared: a pair is 20 lists.
- Each person's pairs alternate: shorter-then-longer, longer-then-shorter, and so on. There is the
  same number of each, and no block is used twice. The order that gives more pairs is used; if
  equal, shorter-then-longer comes first.
- A block must have 10 lists, all of one length.
- Each feature is standardised **within each pair**, without the labels. Ability, pupil size and
  slow changes over the session drop out.

## Cleaning and features

- The shared cleaning, with both eyes averaged as for the N-back. A sample is missing if its
  confidence is under 0.6 (Pupil Labs' own default) or its size is outside 1.5-9 mm.
- One person (sub-041) has pupil size in pixels only and is left out.
- Baseline: the last 1 s of the 2 s fixation before the first digit.
- Main window: from the first digit until 2 s after the last digit.
- The same ten features as the five-dataset model (`combined/features.py`).
- A list is kept if at least half of its baseline and half of its window were recorded. A pair needs
  at least 3 kept lists of each length. A person needs at least half of their lists kept.

## Split, model and scores

- 80/20 by person, fixed by a seed. The repo keeps counts and a checksum, not the people.
- Logistic regression, with equal weight for each person and for both lengths within a person.
- Training people: five-fold cross-validation grouped by person. AUC for single lists and for sets
  of 3, 5 and 10. 95% intervals from 1,000 resamples of people.
- Chance: 200 runs with the two labels swapped at random **for whole pairs**, because the lists of
  one block aren't independent.

**Works:** single-list AUC above chance (p < 0.05). **Goal:** at least 0.80 for sets of 5, the same
bar as rubric row 4. This analysis doesn't replace row 4.

## Checks that go with the result

1. **Same time window.** Both lists are cut at the length of the shorter one. The main window is 2 s
   longer for the longer list, which can change the features by itself. If only the main window is
   above chance, we can't say that memory load caused it. The same-time check is stricter than it
   needs to be: the lists differ mostly at their last digit, which it leaves out.
2. **Order only.** The AUC of "was this the second block of the pair?". It should be near 0.5.
3. **Digit span model.** A model trained on memorize vs listen (the 32 digit span training people)
   is scored here unchanged. It tests whether that signal also follows list length.

## The test group

Scored **once**, after the final version is frozen, with the other locked tests.

## Known limits

- A longer list follows a good block and a shorter list follows a poor one, so mood or effort after
  success can't be separated from list length.
- The people are young and healthy.
- The same laboratory made ds003838. We don't know if anyone took part in both, so the two datasets
  are never pooled as if all people were different.

## Reference

Pavlov, Y. G., et al. *One digit too many* [Data set ds008302]. OpenNeuro.
https://openneuro.org/datasets/ds008302 (preprint: https://doi.org/10.64898/2026.11.01.763481)
