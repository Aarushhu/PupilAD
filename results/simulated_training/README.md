# Training with simulated MCI scores (30 December 2026)

Does adding people with **simulated** MCI scores help a small network tell mild Alzheimer's from healthy?

**Not measurably.** A research screening signal, not a diagnosis, and **not an MCI result**: nobody in this test has MCI.

- **Trained on:** 385 healthy volunteers whose MCI scores are simulated by a formula, plus real El Haj 2022 people.
- **Tested on:** 48 real El Haj people (24 mild Alzheimer's, 24 healthy), each held out in one of five folds.
- **Settings:** 10 epochs, 10 networks averaged per fold.

| Trained on | AUC (95% interval) | Mild AD caught | Healthy cleared |
|---|---|---|---|
| Simulated + real (main) | 0.868 (0.750 to 0.960) | 21 of 24 | 16 of 24 |
| Real people only | 0.859 (0.741 to 0.957) | 20 of 24 | 18 of 24 |
| Shuffled simulated + real | 0.845 (0.718 to 0.956) | 19 of 24 | 19 of 24 |

- Main minus real only: +0.009 (-0.017 to +0.043)
- Main minus shuffled: +0.023 (-0.044 to +0.089)

Both intervals include 0. The same numbers came out on two computers (Google Colab and a Mac).

![Loss over 10 epochs](loss_10_epochs.png)

Loss of the main model on its training people and on the held-out real people.

## What was corrected

The first version gave 0.872 for the main model and 0.858 for real people only. Two problems were fixed:

1. **Leak:** the simulated scores had been worked out with all 48 El Haj people, including those being tested. They are now worked out again in each fold from the training people only.
2. **Uneven training:** the real-only model got about 20 training steps and the main model about 140. All three now get the same number.

More epochs didn't help: the corrected main model scored 0.861 at 30 epochs and 0.866 at 100. The number stays at 10 and was not picked by its AUC.

## Limits

- The simulated scores assume that the pupil response shrinks in MCI. A model trained on them can only learn that assumption back.
- 48 people is a small test, so the intervals are wide.
- Patients and healthy people were tested in different places in the El Haj study.

## Run it again

Open `notebooks/SIMULATED_training_fixed.ipynb` in Colab and choose `open_superdataset_mci.csv`. That file has one row per person, so it is not in this repository.
