# Simulated MCI on real recordings (rubric rows 6 and 7)

Can the pipeline pick out people whose pupil responses carry the change that mild cognitive
impairment (MCI) studies report?

**Nobody in ds003838 has MCI.** The data are real recordings of healthy young adults with a
simulated disease change added ("semi-synthetic"). This supports a screening signal, not a
diagnosis.

## How it works

1. **Start from real data:** the cleaned recordings of the 41 ds003838 people who pass quality
   control (3 s baseline).
2. **Pick patients:** in each repeat, 20 of the 41 people are chosen at random as "simulated
   patients". A person is a patient or healthy within a repeat, never both.
3. **Add the change:** it goes into the patients' memorize-trial traces. It rises across the
   digits to its full size at the last digit, then fades (the same shape as the synthetic
   generator). Listen trials are not changed.
4. **Run the unchanged pipeline:**
   - digit-window means and pupil features are recomputed from the changed traces;
   - the LC Effort Index is fitted without labels;
   - `pupilad.evaluation` scores the four index features with logistic regression, using
     32 development people with 5-fold cross-validation grouped by person. The 9 locked test
     people are not used.
5. **Repeat:** 50 draws of patients per profile, so no single lucky split decides the result.

**No-leak check.** With a zero change the recomputed trial table is identical to the original
(tested). This matters because recomputing values from the stored 20 Hz traces would otherwise
differ by up to 0.015 mm, only in patients. The stored values therefore get the change added to
them, rather than being recomputed.

## The change, from the literature

Granholm et al. (2017), *J Alzheimers Dis* 56(4):1419-1428, Table 3. 918 men aged 56–66, pupil
change at the last digit, digit spans of 3, 6 and 9:

| Profile | Low load (3 → 5 digits) | Near capacity (6 → 9) | Overload (9 → 13) |
|---|---|---|---|
| Amnestic MCI vs normal (53 vs 793) | d = +0.46 (+0.105 mm) | +0.30 (+0.074 mm) | +0.09 (+0.024 mm) |
| Multi-domain MCI vs normal (25 vs 793) | +0.07 (+0.016 mm) | −0.46 (−0.113 mm) | −0.34 (−0.089 mm) |

**Assumptions** (also in the code):
- **Load matching:** loads are matched by difficulty relative to capacity. In ds003838, people
  recall 92% of 5 digits, 46% of 9 and 28% of 13.
- **Converting d to mm:** d is turned into mm with the between-person SD of the
  memorize-minus-listen effect in ds003838 (0.226, 0.245 and 0.260 mm at 5, 9 and 13 digits).
  Granholm's own mm values are similar (+0.082 mm at 3 digits).

## Results

Cross-validated AUC, median over repeats [2.5th–97.5th percentile]:

| Planted change | Repeats | LC Effort Index AUC | Peak dilation alone | Gain over peak |
|---|---|---|---|---|
| None (null) | 20 | 0.51 [0.33, 0.65] | | |
| Amnestic MCI, published size | 70 (50 with peak) | **0.56** [0.30, 0.85] | 0.47 | +0.12 [−0.19, 0.35] |
| Multi-domain MCI, published size | 50 | **0.58** [0.34, 0.78] | 0.52 | +0.03 [−0.28, 0.28] |
| Amnestic MCI × 2 | 20 | 0.74 [0.47, 0.91] | | |
| Amnestic MCI × 3 | 20 | 0.83 [0.70, 0.94] | | |
| Amnestic MCI × 4 | 20 | 0.93 [0.84, 0.99] | | |

Share of repeats reaching the row 6 target (AUC ≥ 0.85):

| Change | Share of repeats |
|---|---|
| Published size | 3% (amnestic), 0% (multi-domain) |
| × 2 | 15% |
| × 3 | 45% |
| × 4 | 90% |

Share of repeats meeting row 7 (gain ≥ 0.05, p < 0.05): 22% (amnestic) and 20% (multi-domain).

## What it shows

1. **Row 6 is not met at the published effect size.**
   - At the size Granholm et al. report, the index separates simulated patients only a little
     better than chance: median 0.56 and 0.58, against 0.51 with no change.
   - That is about what the effect size allows. When two groups differ by d ≈ 0.46 on one
     measure, even a perfect classifier tops out around AUC 0.63.
   - The synthetic sweep (`results/synthetic_sweep/`) gave 0.59 at d = 0.5.
2. **The method works when the change is larger.**
   - The AUC rises steadily with the size of the change.
   - Reaching 0.85 in most repeats takes 3–4 times the published amnestic-MCI change (about
     d = 1.4–1.9 at low load).
   - Published MCI differences are group averages from a different device and an older
     population. Whether individual patients differ more than that is not known.
3. **The index beats peak dilation more often than not, but not reliably.**
   - Peak dilation alone is at chance: 0.47 and 0.52.
   - The index is ahead in the median (+0.12 for amnestic MCI), but with 32 development people
     the gain is significant in only about 1 in 5 repeats.
   - The clear row 7 result is the trial-level one (`results/ds003838/row7_vs_peak_dilation.json`).
4. **Small samples swing widely.** A single split of 32 people ranges from 0.30 to 0.85 at the
   same planted size. Any one number from a 41-person dataset needs this spread next to it.

## v2 changes (see `../redesign_log.md`)

These run on the same 50 patient draws per profile as v1, so every comparison is paired. v1
reproduces exactly on those draws.

| Model | Amnestic MCI | Multi-domain MCI | No change (null) |
|---|---|---|---|
| v1: 4 index features | 0.56 | 0.58 | 0.50 |
| Change 2: targeted feature (low-load effort / load slope) | **0.65** | 0.52 | 0.44 / 0.50 |
| Recall accuracy alone (behaviour planted) | 0.51 | **0.65** | 0.48 |
| Change 3: 4 index features + recall accuracy | 0.58 | 0.62 | 0.50 |

A normative Isolation Forest (redesign change 5) learns what healthy people look like from the
training fold and flags anyone unusual. It gives 0.54 for amnestic MCI, 0.54 for multi-domain
MCI and 0.51 with no change, below v1.

Each change helps the profile it targets, a little. None comes near 0.85. Behaviour uses
Granholm et al. (2017) Table 1 maximum forward span (d = 0.16 amnestic, 0.69 multi-domain), and
digit span was one of the tests used to define MCI in that study. Results are in
`v2_summary.csv` and `v2_runs.csv`.

## Limits

- **The planted change is simplified.** It is added to memorize trials only, with one shape,
  and it is the same size for every patient. Real patients vary.
- **Populations and devices differ.** The reference population (men aged 56–66, handheld 30 Hz
  pupillometer) differs from ds003838 (young adults, Pupil Labs at 120 Hz).
- **Alzheimer's disease profile not included:** no usable published task-evoked effect sizes
  were found for digit span. El Haj et al. (2022) report absolute pupil size, with patients
  and controls tested in different rooms.
- **Two more papers checked (26 Dec 2026). Neither gives a larger effect:**
  - Zeeman et al. (2023), Am J Alzheimers Dis Other Demen, is a scoping review of 8 studies.
    It found smaller task-evoked dilation in Alzheimer's dementia and no consistent difference
    in MCI. It gives no pooled effect size, so there is nothing to plant.
  - David et al. (2025), Brain Communications, doi:10.1093/braincomms/fcaf236 (PMC12280328):
    an auditory oddball with 37 AD patients and 29 controls in the pupil analysis. The group
    main effect was F(1,64) = 3.61, p = .06, partial eta^2 = 0.05, with controls larger.
    That is d = 2 x sqrt(0.05 / 0.95) = 0.46, the same size as the Granholm amnestic-MCI
    change. By AUC = Phi(d / sqrt 2), one measure of that size can't pass about 0.63. The
    group x trial-type interaction was F(6,384) = 4.65, p < .001, so some trial types differ
    more, but only box plots are given per trial type.
  - This fits the row 5 sweep: 0.85 needs d of about 2 per person, and the published
    group differences are under 0.5.

## Reproduce

```
pupilad simulated-mci --workers 7
```

This needs the cleaned ds003838 traces from `pupilad preprocess`. `runs.csv` lists every repeat
and its seed.
