# Longer vs shorter digit lists (ds008302)

**Question:** from the pupil alone, can a model tell a digit list from one that is one digit
shorter, in people it has never seen? Rules were written before scoring:
[`analysis_plan_list_length.md`](../../docs/analysis_plan_list_length.md).

**Answer:** better than chance, but weakly. AUC 0.56 for one list and **0.62 [0.58, 0.66] for the
average of 5 lists**. The goal was 0.80. The longer list did **not** give a bigger pupil response.

117 people were usable: **93 for training, 24 for testing**. These are five-fold cross-validation
scores on the 93. **The 24 test people haven't been scored.** They will be scored once, after the freeze.

| AUC [95% CI] | 1 list | 3 lists | 5 lists | 10 lists |
|---|---|---|---|---|
| **Whole list (main result)** | 0.56 [0.54, 0.58] | 0.60 [0.57, 0.63] | **0.62 [0.58, 0.66]** | 0.67 [0.62, 0.72] |
| Same time window | 0.57 [0.56, 0.59] | 0.62 [0.60, 0.64] | 0.65 [0.62, 0.68] | 0.72 [0.68, 0.76] |
| Memorize-vs-listen model, unchanged | 0.48 [0.47, 0.50] | 0.47 [0.45, 0.49] | 0.46 [0.43, 0.49] | 0.44 [0.39, 0.48] |

For the first two rows p = 0.005, the smallest value 200 label swaps can give. Block order alone
gives 0.50, so the up/down balancing worked.

## What it means

- **The pupil differs a little between lists one digit apart**, in people the model hasn't seen.
- **The memorize-vs-listen model doesn't follow list length.** It scores slightly under 0.5, so it
  leans the wrong way. Our digit span result shows memorizing vs listening. It shouldn't be
  described as a measure of how many digits someone is holding.
- This isn't an Alzheimer's test, and it doesn't change rubric row 4.

## Which way the pupil moves (exploratory, not in the plan)

Looked at after the scores, on training people only, to explain the third row.

- In the same time window, the last fifth was **0.044 mm smaller** for the longer list
  [0.033, 0.056]. Over the whole list the highest point didn't clearly differ (+0.013 mm
  [-0.001, 0.026]).
- One possible reason: the pupil may grow as the list nears its end and the answer is due. At the
  same moment, a shorter list is closer to its end. Another is that a longer list starts from an
  already larger pupil. Neither was tested.
- So the same-time result doesn't show that more memory load makes the pupil bigger.

## Limits

- One digit is a small difference, near each person's own limit.
- A longer list always follows a good block and a shorter one a poor block.
- Healthy adults aged 18-32 only.

[`simulated_check.json`](simulated_check.json) is from **made-up** people and only checks the code.

## Run it again

```
pupilad list-length extract --input <raw folder> --output <folder outside git>
pupilad list-length score --input <that folder> --jobs 4
```
