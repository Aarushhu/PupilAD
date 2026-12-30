# PupilAD superdataset: training guide

## What is in it

| File (about 10 MB in total) | Rows | Where it may go |
|---|---|---|
| `superdataset_trials.parquet` | 80,377 pupil trials from 393 people | Your computers or a private Colab |
| `PRIVATE_superdataset_people.csv` | 2,871 people: 476 with a pupil value, 2,395 from ADNI | **Your computer only** |
| `PRIVATE_superdataset_adni_visits.csv` | 9,519 visits of the same 2,395 people | **Your computer only** |

No value was changed or made up. Blank means not measured. Each person is always in one fold, so nobody is in training
and validation at once. Locked test people are left out.

## Run it on the Mac, with the data on the external drive

Put `build_linked_dataset.py`, `build_superdataset.py` and `train_superdataset.py` in the repo's `scripts` folder. From the
repo folder:

```
DRIVE="/Volumes/11-27-2021-Ambi/Aarush PupilAD Dataset"
OUT="$DRIVE/13_superdataset"
.venv/bin/python scripts/build_superdataset.py --drive "$DRIVE" --repo . --out "$OUT"
.venv/bin/python scripts/train_superdataset.py --data "$OUT" --repo . --out results/superdataset
```

If the Mac can't write to the drive, use `OUT="data/superdataset"`. It needs about 10 MB, and git ignores that folder.

| Option | What it does |
|---|---|
| `--task effort` or `--task flag` | Train one network only |
| `--epochs 100 --patience 15` | Change the training length |
| `--rehearse` | Practise the final test on ordinary training people |

Don't commit `effort_net.pt` or `flag_net.pt`. The second was trained on ADNI.

## Run the effort network in Colab

Open `PupilAD_effort_network.ipynb` in Colab and upload `train_superdataset.py` and `superdataset_trials.parquet` when asked.
**Never upload a file with `PRIVATE` in its name.** The flag network stays on your computer.

## Results in people left out of training

![Training and validation](superdataset_training.png)

Top: loss at each epoch in the five rounds. Bottom: AUC against simple models.

| Question | Simple model | Network | Goal |
|---|---|---|---|
| Harder vs easier trial, 5 trials averaged | 0.72 shared; 0.77 one per task | **0.78** [0.75, 0.80] | 0.80, just missed |
| MCI or dementia vs normal, ADNI | 0.854 | **0.859** [0.845, 0.873] | 0.85, reached in validation |
| MCI vs normal, ADNI | 0.808 | 0.814 [0.795, 0.831] | |
| Dementia vs normal, ADNI | 0.983 | 0.985 [0.980, 0.990] | |
| Mild AD vs healthy, El Haj, 48 people | 0.873 | 0.877 [0.755, 0.970] | |

- **Effort:** the network beats one shared simple model by 0.062 [0.045, 0.080]. It doesn't clearly beat one simple model per
  task: +0.006 [-0.003, 0.015].
- **Flag:** the network beats the simple model by 0.005 [0.001, 0.008]. The plan asked for at least 0.01, so **the simple model
  is the one to use.**
- **Follow-up visits didn't help:** 0.859 with all 9,519 visits, 0.860 with one visit each.
- **The pupil didn't clearly help the flag:** 0.877 with it and 0.856 without in El Haj, a gain of 0.021 [-0.036, 0.080].
- **At the cut-off that catches 85% of impaired people, 67% of normal people are cleared.**
- **Tau:** the network's flag score follows p-tau217 in ADNI (0.51, 735 people). In normal people alone it is 0.16, and that
  mostly reflects age and APOE4: with the simple model, 0.17 falls to 0.04 (p = 0.47) once both are accounted for. That
  last check was added after seeing the result.

## How the training works
1. Five rounds. Each holds out a different fifth of the people.
2. In each round, 15% of the training people decide when to stop. The held-out fifth is never used for that.
3. The epoch with the lowest loss in those people is kept: 8 to 35 for effort, 6 to 141 for the flag.
4. Three networks with different random starts are averaged.

## The final test: once, at the end

Freeze the design, write the date and commit in the ELN, then:

```
.venv/bin/python scripts/build_superdataset.py --drive "$DRIVE" --repo . --out "$OUT" --locked
.venv/bin/python scripts/train_superdataset.py --data "$OUT" --repo . --out results/superdataset --final-test
```

It scores the 598 locked ADNI people and the locked pupil people. It covers the same people as
`pupilad battery-screen --run-test` and `pupilad combined-score --run-test`, so **run them all at the same frozen version.** A
second look isn't a locked test any more.

## Limits
- Pupil, diagnosis and tau are never all in one person. The flag in ADNI uses **no pupil data**, so its 0.86 is a result about
  memory tests, not about the pupil.
- ADNI diagnoses rest partly on memory tests, so part of the 0.86 is built in.
- ADNI's tests were given by a person, not a screen.
- El Haj's patients and healthy people were tested in different places.
- The 211 people from datasets with only patients or only healthy people, and no memory score, don't train the flag. Using them
  would teach the network to recognise the dataset. Of these, 167 people train the effort network.
- A screening signal for research, not a diagnosis.
