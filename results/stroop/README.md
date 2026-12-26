# Stroop replication (rubric row 1)

Dataset: Ziaka & Protopapas, single-item and multi-item Stroop with pupillometry (OSF
[fxgkd](https://osf.io/fxgkd/)). 42 people, EyeLink 1000 Plus at 1000 Hz. The contrast is
incongruent vs **neutral** (a row of Xs). Each condition has a letter-scanning baseline that
corrects for eye position.

## How to rerun

```
pupilad stroop-preprocess --raw-dir <archive folder> --derived-dir <local folder>
pupilad stroop-replicate  --raw-dir <archive folder> --derived-dir <local folder>
```

Preprocessing parses the 1.9 GB of sample reports once. It caches them as parquet in the
derived folder and writes `block_means.csv`, one row per person, task, condition and block of
5 items. Raw data, cached samples and per-person tables stay in the local derived folder. Only
`row1_stroop_replication.json` is committed.

## Pipeline

- Tracker units to mm: 6 mm = 8774.889 units, from the authors' artificial-pupil recording.
- The project's shared cleaning (`pupilad.preprocessing.clean_signal`). Blinks, lost pupil
  and sizes outside 1.5–9 mm are invalid. Each invalid stretch is widened by 100 ms, gaps up
  to 0.5 s are filled, and the signal is low-pass filtered at 4 Hz on a 100 Hz grid.
- Items are grouped into blocks of 5 exactly as in the authors' `Preprocessing_Pupil.R`,
  with their exclusions (sym46 and sym62 from all tasks, 2 from DTB, 2 from SNI).

## Results

| Effect (per person, mean over 12 blocks) | SNI | STB | SLR | Published |
|---|---|---|---|---|
| Stroop: (INC − scan) − (CTR − scan), mm | +0.025, p = .004 | +0.044, p = .014 | +0.044, p = .006 | SNI p = .011, STB p = .014, SLR p = .006 |
| Scanning: experimental − scan, mm | +0.024, p = .004 | +0.258, p < .001 | +0.295, p < .001 | all p < .001 |
| Time course: slope per block, mm | −0.003, p = .004 | −0.010, p < .001 | −0.010, p < .001 | all negative, p ≤ .023 |

**All 9 effects that can be tested replicate** (same sign, p < .05 where the paper found
p < .05). Stroop effect sizes are d_z = 0.41–0.49, and 39–40 people are included per task.

- **Agreement with the authors' own table (`all.txt`).** Our block means correlate r ≥ 0.996
  with theirs (STB, SLR and DTB r > 0.9998). The median difference is under 0.005 mm.
  Per-person Stroop effects correlate r = 0.95 (SNI) to 0.999.
- **Our test against their mixed model.** On their table, our per-person t-test gives t² close
  to their F: STB 6.6 vs 6.61, SLR 8.3 vs 8.29, DTB 2.2 vs 2.53, SNI 10.3 vs 6.41.
- **DTB (dense multi-item) can't be rebuilt from raw samples.** The incongruent file
  `INC_Cl_SR2.txt` is read by the authors' script but isn't in the OSF archive. On their table,
  DTB is not significant (p = .14), as published (p = .120).
- **Valid samples before gap filling:** SNI 87%, STB 96%, SLR 96%, DTB 97%.

Claim wording: these show that the pipeline measures a known effort effect. They are not a
diagnostic result.
