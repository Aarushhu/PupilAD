# PupilAD synthetic digit span dataset

**Every person in this dataset is computer-generated. No real person's recording is included.**

- Generator: `src/pupilad/synthetic/digit_span.py`, SHA-256 fingerprint `42188967a92ddccb` (first 16 characters, line endings normalized)
- Command: `pupilad synthetic-digitspan --out <folder> --n-per-group 40 --effect-d 0.0 --seed 101`
- The same command always produces the same files; compare them with `checksums.sha256`.

## Design

- 80 made-up people, half "healthy" and half "planted", in random order.
- Same layout and trial structure as OpenNeuro ds003838 (Pavlov et al., 2022): 162 digit span
  sequences per person at 5, 9 and 13 digits, 108 memorize and 54 listen, 120 Hz, both eyes.
- **Planted effect:** the "planted" group has 0.000 mm extra memorize-minus-listen
  dilation at 5 digits (Cohen's d = 0.0, relative to the between-person SD in
  the real data). Nothing else differs between the groups.
- Realistic noise: slow drift, trial-to-trial fluctuation, blinks, sensor noise, and tracking
  loss, including some poorly tracked people that quality control should exclude.
- Group-level settings (means, spreads, correlations) come from this project's analysis of the
  real ds003838 data; no individual's data is copied.

## Files

| File | Contents |
|---|---|
| `slim/sub-*.parquet` | pupil samples: time, eye, confidence, diameter (mm), blink flag |
| `raw/sub-*/pupil/*_events.tsv` | digit onsets, coded as in ds003838 |
| `raw/sub-*/beh/*_beh.tsv` | recall scores for memorize trials |
| `raw/participants.tsv` | age, sex, dominant eye, NASA-TLX (random, unrelated to the pupil) |
| `ground_truth.tsv` | **the answer key**: group and planted values. The analysis pipeline never reads it; only the final scoring step uses the group column. |
| `generator_settings.json` | the exact settings used |
