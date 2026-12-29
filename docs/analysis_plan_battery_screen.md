# Plan: can the battery's task scores flag MCI or Alzheimer's?

Written 29 Dec 2026, before any score was compared with a diagnosis. Only counts of people were seen.

## Why

No open dataset we found has raw pupil recordings from both patients and healthy people. But the battery also
records how well a person does each task. ADNI has similar task scores with a diagnosis, so this part
can be trained and tested on real patients. **It uses no pupil data.**

## People

ADNI, each person's first visit with all the scores below, a diagnosis within 90 days, age, sex and
education. About 3,000 people: 1,200 cognitively normal (CN), 1,330 MCI, 470 dementia. In ADNI,
"dementia" is mostly clinical Alzheimer's.

20% of people, balanced by diagnosis, are locked and scored **once**. Everything else uses five-fold
cross-validation on the other 80%.

## Models (logistic regression)

| Name | Inputs |
|---|---|
| Age, sex, education | the baseline |
| Current battery | baseline + animals named in 60 s |
| **Upgraded battery** | current + word list: words learned over 5 tries, words recalled after 30 min |

Extra, development people only: digit span forward and backward added to the current battery (ADNI1 only,
about 800 people); gradient boosting in place of logistic regression. Boosting replaces logistic only if
it raises the cross-validated AUC of the main test by 0.01 or more.

## Tests

- **Main test:** upgraded battery, MCI or dementia vs CN, on the locked people. **Target: AUC of at
  least 0.85.** 0.80-0.84 is partly met.
- Also reported whatever they show: MCI vs CN and dementia vs CN; all three models; accuracy, balanced
  accuracy, sensitivity and specificity at a cut-off fixed on the development people (85% sensitivity).
- **Not based on the diagnosis:** correlation of the score with plasma p-tau217 drawn within a year,
  in locked people.

## Limits known in advance

- **Partly circular.** ADNI diagnoses rest on memory tests (a story recall test, MMSE, CDR). The word list
  isn't one of the entry criteria, but clinicians can see it and it measures the same ability.
- ADNI people are mostly white, well educated and pre-screened. Real-world accuracy would be lower.
- ADNI tests are given by a person. The battery's versions would be on a screen.
- This doesn't change rubric row 6, which is about the pupil, and can't show what the pupil adds.
- A screening signal, not a diagnosis.

## Addition after the development scores, before the locked test (29 Dec 2026)

Development AUCs for the upgraded battery: 0.846 (MCI or dementia), 0.80 (MCI), 0.98 (dementia). Boosting
was worse than logistic regression, so it isn't used.

**One more model, "extended battery":** upgraded + words recalled right after a second list, words
recognised after the delay, and Trails A and B times (a task that can run on a screen). A missing value
gets the middle value of the training people. A missing Trails B is also marked, because some people
can't finish it. Chosen because these are common tests that suit a screen, not by trying many sets.

**The main test doesn't change.** The extended battery is reported next to it, and doesn't replace it if
it does better. No other model will be tried before the locked test.
