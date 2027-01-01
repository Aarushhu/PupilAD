# Continue here

Last updated 29 Dec 2026.

## The goal

**Task battery -> pupil response -> LC Effort Index -> signs of LC and tau change -> flag possible MCI
or Alzheimer's for follow-up.** A screening signal, not a diagnosis. Check every step against it.

- Whole project on one page: [`results/goal_map/`](../results/goal_map/)
- Newest results: [`results/directed_index/`](../results/directed_index/)
- All 12 rows: [`results/scorecard.md`](../results/scorecard.md) (7 of 12 met)

## Set up (Windows, Git Bash)

Needs Python 3.12. If the repo is already on the laptop, run `git pull` instead of cloning.

```
git clone https://github.com/Aarushhu/PupilAD.git
cd PupilAD
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e . --no-deps
export OMP_NUM_THREADS=1
```

Check that it works (about 1 minute):

```
.venv/Scripts/python -m pytest -q tests/test_directed_index.py
```

## What runs without any data

| Command | What it does | Time |
|---|---|---|
| `.venv/Scripts/pupilad goal-map` | Redraws the goal map | seconds |
| `.venv/Scripts/pupilad directed-index chain --workers 3 --out rerun` | Simulated tau to MCI and AD | about 20 min |
| `.venv/Scripts/pupilad directed-index tau --workers 4 --out rerun` | Simulated tau link | about 45 min |

`--out rerun` keeps the committed results safe. The numbers should match the committed files. Don't
commit the `rerun` folder.

## What needs data

The datasets aren't in git. Plug in the external drive and copy from `Aarush PupilAD Dataset`. Never
commit them.

| Command | Copy this from the drive | To |
|---|---|---|
| `directed-index mci`, `directed-index reliability` | `11_current_cleaned_data_29_Dec/ds003838/derived` | `data/ds003838/derived` |
| `directed-index patients` | `03_mild_AD_digit_span/2021-4568.a1.xlsx` | `data/patient_ad/` |
| Other tasks | `11_current_cleaned_data_29_Dec/` (see its README) | `data/` |

**Don't use `02_ds003838_digit_span/derived`.** It is an older version and gives different numbers.

## Superdataset: build, check and train

Needs the drive. On a Mac, use `bin` instead of `Scripts`, and
`DRIVE="/Volumes/11-27-2021-Ambi/Aarush PupilAD Dataset"`.

```
DRIVE="path to Aarush PupilAD Dataset"
OUT="data/superdataset"
.venv/Scripts/python scripts/build_superdataset.py --drive "$DRIVE" --repo . --out "$OUT"
.venv/Scripts/python scripts/check_superdataset.py --data "$OUT" --drive "$DRIVE" --repo .
.venv/Scripts/python scripts/train_superdataset.py --data "$OUT" --repo . --out results/superdataset
.venv/Scripts/python scripts/check_superdataset.py --data "$OUT" --drive "$DRIVE" --repo . --results results/superdataset
```

Go on only after `ALL CHECKS PASSED`. Never share or commit a file with `PRIVATE` in its name. **The final test
hasn't been run.** Results: [`results/superdataset/`](../results/superdataset/).

## Next steps, in order

1. **Make the score steadier (row 3).** It is 0.62 / 0.48 and needs 0.70. Two options:
   - more trials per person: about 2.5 times as many are needed;
   - combining several tasks into one index.

   Questions for Aarush to answer first:
   - Which public dataset has enough trials, or several tasks, from the same people?
   - Which number decides row 3: odd/even or the median of random splits?
   - What result would count as success, written down before scoring?
2. **Run the whole battery once on Aarush**, from recording to index. The code is ready and checked
   ([results](../results/battery_check/)); the session itself is not done. The easiest way is the
   [browser app](app.md): enter the age, take the ruler picture, and the index appears on the Results
   page. Or use the PsychoPy script, about 20 minutes:

   ```
   python -m venv .venv-psychopy          # Python 3.12, once
   .venv-psychopy/Scripts/python -m pip install -r requirements-battery.txt
   .venv-psychopy/Scripts/python scripts/run_task_battery.py
   .venv/Scripts/pupilad extract-webcam --subject_id ID
   .venv/Scripts/pupilad battery-score --subject_id ID --mm-per-px SCALE
   ```

   On a Mac, use `bin` instead of `Scripts`. **SCALE:** at the start of the recording, hold a ruler
   beside the eye. In a video frame, divide the mm on the ruler by the pixels they cover. Without it
   there is effort in pixels but no index.
3. **Ask the Festa (UCSD) and Martinez-Flores (Barcelona) teams** to run our scoring code on their
   data. This is the most direct way to test the tau link in real people.

## Rules to keep

- Write the plan and commit it **before** scoring. Log every change in
  [`results/redesign_log.md`](../results/redesign_log.md).
- Don't score the locked test people until the final version is frozen. They are scored once.
- Never commit datasets, ADNI files, recordings of people, or tables with one row per person.
- Record only Aarush. No testing on anyone else.
- Say which results are real, published or simulated.
- `git pull` before starting and push when finished, so the two laptops don't clash.
