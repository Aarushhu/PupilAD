# Training plan: PupilAD superdataset

Written 29 Dec 2026, before any model below was trained.

## Data rules
- Original values are never changed. Nothing is filled in or matched between people. New columns only label rows
  (`impaired`, `fold`, `used_for`). Scaling happens inside the training code, from training people only.
- **More people:** ADNI people no longer need every test. One task score and a diagnosis within 90 days is enough;
  the network is told which values are missing. The 598 locked ADNI people and the project's other locked people
  are left out of the files.

## Why two networks
A pupil effort label (harder/easier trial) and a diagnosis label exist in different people. One network can't
honestly learn both from rows that lack one of them.

| | Network 1: effort | Network 2: flag |
|---|---|---|
| Question | Is this trial harder or easier, from the pupil? | Is this person impaired (MCI or dementia)? |
| People | Training people of the five datasets, plus ds008302 | ADNI and El Haj for the diagnosis; four pupil datasets help through a second output, memory from the pupil |
| Inputs | 10 pupil features, and which task it is | Age, sex, education, task scores, APOE4, pupil effort, and what is missing |
| Not used as input | baseline size, data quality | **MMSE** (part of the diagnosis), **tau** (kept as an outside check) |
| Main score | Mean AUC of the five datasets, 5 trials averaged | AUC in ADNI, impaired vs normal |
| Known before | 0.71, one shared logistic model | 0.846, logistic, 2,390 people |
| Target | 0.80 | 0.85 |

Datasets with only patients or only healthy people are **not** used for the diagnosis. The network would learn to
recognise the dataset instead.

## Epochs and validation
- Five folds by person. Each person is validated by a network that never saw them.
- Inside each training part, 15% of people are set aside to pick the best epoch (early stopping). The fold being
  validated is never used for that.
- Network 1: up to 60 epochs, patience 8. Network 2: up to 300 epochs, patience 30. Three random starts are
  averaged. Settings are fixed here and not tuned on the results.
- Each source and class is balanced in the loss, so belonging to a study says nothing about the diagnosis.

## Comparisons (reported whatever they show)
1. Network vs logistic regression on the same people and folds. **The network is only worth using if it is better by
   0.01 or more and the 95% interval is above 0.**
2. Network 1: also vs a separate logistic model for each task.
3. Network 2: trained with and without the extra ADNI people, scored on the same 2,390.
4. Network 2: with and without the pupil, in El Haj (48 people). Few people, so a wide interval is expected.
5. Network 2 score vs p-tau217 in ADNI, in everyone and in normal people.

## Final test
The locked people are scored once, by hand, with `--final-test`, after the design is frozen. Not run here.
A rehearsal on ordinary training people checks that the code works.

## Amended before any training (29 Dec 2026)
Loosening the ADNI rule added only 5 people (2,395, not 2,390): most of the other diagnosed people have no battery
task scores. **So follow-up visits are used instead:** 9,519 visits of the same 2,395 people, as training rows only.
- A person's visits all stay in one fold, and each person has the same total weight however often they came.
- Validation always uses one visit per person, the one used before.
- **Comparison 3 is now:** trained on every visit vs one visit each, scored on the same people.
