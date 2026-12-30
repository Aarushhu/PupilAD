# PupilAD Linked v1: guide

One row per real person. Each row holds only what was measured in that person. Nobody is matched to somebody
else, nothing is filled in, and locked test people are left out.

| File | People | Share it? |
|---|---|---|
| `pupilad_linked_people.csv` | 476, all with a pupil value | Keep private until each source's licence is checked |
| `PRIVATE_pupilad_linked_with_adni.csv` (you build it) | 2,866 = 476 + 2,390 ADNI | **Never.** One row per ADNI person |

## Build it on your Mac

From the repo folder, with the drive plugged in and the script saved in `scripts/`:

```
.venv/bin/python scripts/build_linked_dataset.py --drive "/Volumes/11-27-2021-Ambi/Aarush PupilAD Dataset" --repo . --out data/linked --adni
```

`data/` is ignored by git. It takes a few seconds.

## Main columns

| Column | Meaning |
|---|---|
| `pupil_effort` | Response in the harder condition minus the easier one. `contrast` says which two; `pupil_unit` gives the unit |
| `pupil_effort_z` | The same, in SDs from healthy people of the same study and age group. **Use this to compare studies** |
| `score`, `score_name`, `score_z` | The person's own task score, what it is, and its SDs from healthy people |
| `mmse`, `span_forward`, `span_backward` | Filled for El Haj (48) and part of ADNI |
| `reaction_time_ms` | Median, both oddball studies |
| `lc_activity` | LC brain activity, ds001242 |
| `diagnosis` | healthy, MCI, mild AD, dementia |
| `plasma_ptau217`, `apoe4_copies`, `animals_60s`, `words_recalled`, `education` | ADNI version only |

## Results

![Results](pupilad_linked_results.png)

Left: correlations between things measured in the same people. Right: El Haj, one point per person.

| Pupil effort vs memory | People | r [95% CI] |
|---|---|---|
| El Haj, backward span | 48 | +0.35 [0.08, 0.59] |
| ds003838, recall at 13 digits | 32 | +0.39 [0.05, 0.66] |
| ds008302, memory span | 84 | +0.14 [-0.10, 0.36] |
| N-back, d-prime | 101 | +0.09 [-0.11, 0.29] |
| **All four pooled** | **265** | **+0.20 [-0.03, 0.41]** |

- **The main test isn't met**, because the pooled range includes zero. The first three were known beforehand.
- **Pupil vs MMSE (El Haj):** +0.44 with both groups mixed, but -0.12 [-0.38, 0.19] once group is accounted for. The
  +0.44 comes from the patient and healthy groups differing on both.
- **Speed:** no link with pupil effort in either oddball study (both about 0.00).

| ADNI, adjusted for age | Everyone | MCI only | Normal only |
|---|---|---|---|
| Tau vs MMSE | -0.36 (648) | -0.31 (208) | +0.03 (356) |
| Tau vs words recalled | -0.37 (735) | -0.28 (240) | -0.04 (402) |
| Tau vs animals named | -0.25 (735) | -0.15 (240) | +0.01 (402) |

- **MMSE and backward span go together equally in both studies** when groups are mixed: 0.47 in El Haj, 0.48 in ADNI.
- **But MMSE can't stand in for tau in normal people**, where the two are unrelated here.
- **Pupil vs tau stays unknown.** With MMSE, backward span and diagnosis shared, the two datasets allow any
  correlation from -0.85 to +0.39 (66 ADNI people). With MMSE and diagnosis: -0.98 to +0.46 (434). With MMSE alone:
  -0.99 to +0.58 (434). These ignore sampling error, so the real ranges are wider.

## How to use it
- Test pupil links **within a study**, then pool the results. Don't put raw `pupil_effort` from all studies in one model.
- Don't train "patient vs healthy" across studies. The study itself would give the answer away.
- Use the ADNI rows for task scores vs diagnosis and tau, as a separate model.

## Limits
- Only 48 people have pupil and MMSE. They were tested in two places: patients in a clinic, healthy people at a university.
- ds008302 has no easy condition, so its value is the response to 7-digit lists. On average it is slightly negative.
- N-back "harder" means a target, not a bigger memory load. Its key presses were logged late in places, so the
  authors' corrected `hit` and `fa` are used. **Don't use `acc_corrected`: it isn't repaired.**
- Oddball values are % of baseline. The MCI oddball has no healthy group, so its `pupil_effort_z` is blank.
- This is a research table, not a diagnosis. `PLAN.md` has the rules and every change made after seeing results.
