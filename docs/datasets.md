# Datasets in PupilAD

Written 27 December 2026. Numbers for finished analyses come from `results/`. Numbers for the new
datasets come from the published papers and from the files themselves; **both have now been scored
([mild AD](../results/patient_pilot_ad/), [MCI](../results/mci_oddball/))**.

## Summary

| Dataset | Real or simulated | People | Role | Status |
|---|---|---|---|---|
| ds003838, digit span | Real | 86 healthy adults (41 pass quality control) | Build and test the pupil algorithm | Done |
| Stroop | Real | 42 | Check the pupil cleaning on another task | Done |
| Auditory oddball | Real | 68 young, 66 older adults | Check the cleaning again, including older adults | Done |
| N-back (Robison & Garner, OSF eacu5) | Real | 179 young adults (127 usable) | More people for the five-dataset model | Done: [results](../results/combined/) |
| ds008302, adaptive digit span | Real | 124 young adults (117 usable) | Longer vs shorter lists; no listening condition | Training people done: [results](../results/list_length/) |
| ds001242, threat and detection task | Real | 52 younger and older adults (44 with pupil values) | Pupil vs LC activity, a pilot | Done: no clear relation, [results](../results/pupil_link/) |
| ADNI | Real | 1,303 with plasma pTau217 | Link tau to cognition; Stage 2 | Done (Stage 2 v1) |
| **Mild Alzheimer's, digit span** | Real | 24 mild AD, 24 healthy | Small pilot: AD vs healthy | Done: AUC 0.82 [0.68, 0.93] |
| **MCI, visual oddball** | Real | 67 with MCI | Check the pipeline on people with MCI | Done: both tests passed |
| **Tau + pupil** | Simulated | Made up | Test the whole pipeline with a known tau–pupil link | Done: [results](../results/tau_pupil_sim/) |

## New dataset 1: mild Alzheimer's disease, digit span

- **Source:** El Haj et al. (2022), open supplement to the paper.
- **People:** 24 with a clinical diagnosis of probable AD, mild stage (mean age 72.3, MMSE 22.6)
  and 24 healthy older adults (mean age 71.0, MMSE 27.9), matched on sex, age and education.
- **Task:** forward and backward digit span, with counting aloud as the control condition.
- **Recording:** Pupil Labs eye-tracking glasses, 200 Hz, dominant eye.
- **What is shared:** one row per person: group, MMSE, forward and backward span, and mean pupil
  size (mm) in each of the three conditions.
- **Published result:** pupils were smaller in AD, and grew less from counting to the span tasks.

| Mean pupil size, mm (SD) | Mild AD | Healthy |
|---|---|---|
| Counting | 1.67 (0.33) | 2.09 (0.62) |
| Forward span | 1.98 (0.36) | 2.85 (0.68) |
| Backward span | 2.12 (0.39) | 3.36 (0.49) |

- **Limits:** no raw recordings, so the LC Effort Index can't be computed. Patients were tested in
  a memory clinic and controls at a university, so the setting could explain part of the gap. The
  gap is much larger than the d of about 0.5 in the other studies this project uses.

## New dataset 2: mild cognitive impairment, visual oddball

- **Source:** Martínez-Flores (2026), Zenodo, CC BY 4.0.
- **People:** 67 older adults with MCI. No healthy group.
- **Task:** 120 trials, each a 2 s grey mask and then a 2 s letter-and-number string; 20% red
  targets and 80% blue distractors.
- **Recording:** Tobii 5L, both eyes, 33 Hz.
- **What is shared:** the raw samples of 7,970 trials (trial 1 is missing for everyone), with only
  the last 0.2 s of each mask, plus a cleaned file with 5,989 accepted trials from all
  67 people.
- **Limits:** no age, diagnosis details, test scores or tau. It can't show MCI vs healthy, and it
  shouldn't be compared with healthy people from another dataset, because the device and task
  would differ too.

## Data on request: Alzheimer's disease, pupil and locus coeruleus MRI

David et al. (2025) recorded 40 people with AD and 30 controls. The raw data are available from
the authors on reasonable request, after a material transfer agreement with Imperial College
London. We have not requested them.

## Superdataset

One table of 2,871 real people, built on 29 December 2026 from the datasets above. It has 2,395 people from
ADNI, with no pupil data, and 476 with a pupil value: n-back 101, auditory oddball 93, ds008302 84,
El Haj 48, ds001242 44, MCI oddball 43, ds003838 32 and Stroop 31. A second table has 80,377 pupil trials
from 393 people. Nobody is matched to anyone else, nothing is filled in, and locked test people are left out.

- **Built locally** with `scripts/build_superdataset.py`. It isn't in git.
- **The ADNI part is private.** Never share or commit a file with `PRIVATE` in its name.
- **N-back warning:** don't use the `acc_corrected` column. Its key presses are logged one trial late. Use the
  authors' `hit` and `fa`.

Results: [superdataset](../results/superdataset/).

## The gap

We found no open dataset with pupil recordings and tau from the same people. The pupil datasets
have no tau, and ADNI has no pupil recordings. The tau + pupil dataset is therefore
simulated, and its tau–pupil link is assumed. It can test the pipeline. It can't show that the
link exists.

## Draft text for the paper

> **Datasets.** We developed the pupil pipeline on one public digit span dataset (Pavlov et al.,
> 2022) and checked its signal processing on public Stroop and auditory oddball datasets. We used
> ADNI to examine the relation between plasma pTau217 and cognition. To extend testing to
> patients, we identified two more open datasets: a digit span study of 24 people with mild
> Alzheimer's disease and 24 matched controls (El Haj et al., 2022), and raw recordings from 67
> people with mild cognitive impairment during a visual oddball task (Martínez-Flores, 2026).
>
> **Limitations.** We found no open dataset with pupil recordings and tau measured in the same
> people. We therefore tested the combined pipeline on simulated data with an assumed
> tau–pupil link. This can show whether the pipeline would detect such a link, but not whether
> the link exists.

Put this in your own words, and change "plan to" once the tests are done.

## References

- David, M. C. B., et al. (2025). Pupil-linked arousal, cortical activity, and cognition in
  Alzheimer's disease. *Brain Communications, 7*(4), fcaf236.
  https://doi.org/10.1093/braincomms/fcaf236
- El Haj, M., Chapelet, G., Moustafa, A. A., & Boutoleau-Bretonnière, C. (2022). Pupil size as an
  indicator of cognitive activity in mild Alzheimer's disease. *EXCLI Journal, 21*, 307–316.
  https://doi.org/10.17179/excli2021-4568
- Festa, E. K., et al. (2026). *Alzheimer's & Dementia*. https://doi.org/10.1002/alz.71363 (source of
  the published tau link, r = -0.36; no data used)
- Kim, A. J., Morales, S., Senior, J., & Mather, M. Auditory oddball with pupillometry [Data set].
  OSF. https://osf.io/xbcr5/ (preprint: https://doi.org/10.1101/2025.10.02.680040)
- Lee, T.-H., et al. (2018). Arousal increases neural gain via the locus coeruleus-norepinephrine
  system in younger adults but not in older adults. *Nature Human Behaviour*. Data:
  https://openneuro.org/datasets/ds001242 and https://osf.io/zw8aj/
- Martínez-Flores, R. (2026). *Anonymized pupillometry data from older adults with mild cognitive
  impairment during a visual oddball task (33 Hz)* [Data set]. Zenodo.
  https://doi.org/10.5281/zenodo.23160276
- Pavlov, Y. G., Kasanov, D., Kosachenko, A. I., Kotyusov, A. I., & Busch, N. A. (2022).
  Pupillometry and electroencephalography in the digit span task. *Scientific Data, 9*(1).
  https://doi.org/10.1038/s41597-022-01414-2
- Pavlov, Y. G., et al. *One digit too many* [Data set ds008302]. OpenNeuro, CC0.
  https://openneuro.org/datasets/ds008302 (preprint: https://doi.org/10.64898/2026.11.01.763481)
- Ziaka, L., & Protopapas, A. (2022). *Cognitive control beyond single-item tasks* [Data set].
  OSF. https://osf.io/fxgkd/

ADNI has its own required acknowledgement text. Copy it from the ADNI data use agreement.
