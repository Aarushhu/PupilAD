# Analysis plan: from the pupil to cognition and the LC

Written 28 Dec 2026, before any of these relationships was computed.

## Why

The project's idea is a chain: task -> pupil -> cognitive ability -> tau. ADNI links ability to tau.
Two links are weak: whether a person's pupil response says anything about **how well they think**,
and whether it reflects the **locus coeruleus (LC)**, where tau appears early. This plan tests both
on open data. Neither test involves tau, so neither can show that the pupil tracks tau.

## Test 1: pupil and memory span (ds008302)

- **People:** the 93 training people of the list-length analysis. The 24 locked people aren't used.
- **Same task for everyone:** only lists of exactly **7 digits**, the most common length. People
  with a longer span also saw longer lists, and list length changes the pupil by itself. A person
  needs at least 5 kept lists of 7.
- **Pupil response:** mean baseline-corrected pupil (mm) from the first digit to 2 s after the
  last, averaged over those lists. Cleaning, baseline and trial rules as in
  [`analysis_plan_list_length.md`](analysis_plan_list_length.md).
- **Memory span:** mean list length of the person's blocks from the first time the length went
  down. Before that the task is still climbing to their level.
- **Main test:** Spearman correlation adjusted for the baseline pupil size, two-sided, p < 0.05.
  No direction is predicted: published work reports both. With 84 people, a correlation of about
  0.30 is found 80% of the time.
- **Checks:** without adjustment; adjusted for when in the session the 7-digit lists came; and the
  odd/even reliability of the pupil response, which limits how large a correlation can be.

**The same question in two other datasets (secondary, Holm-corrected together):**

| Dataset | People | Pupil | Ability | Adjusted for |
|---|---|---|---|---|
| ds003838 | the 32 training people | average effort (memorize minus listen, mean of 5, 9, 13 digits) | share of digits recalled at 13 | mean baseline pupil |
| El Haj et al. (2022) | 24 mild AD, 24 healthy | rise, counting to backward span | backward span | group (AD or healthy) |

The group adjustment matters: without it, any difference between patients and healthy people would
look like a link to ability. In the El Haj data, the group difference and the rise vs MMSE slope
were already known; the rise vs span relation within groups wasn't. In ds003838, an earlier
exploratory check on all 41 people related recall to one part of the 9-digit response (rho = 0.24,
95% CI -0.09 to 0.53), so that test isn't fully blind.

## Test 2: pupil and LC (ds001242), a pilot

- **Planned first: LC scans. Dropped before any pupil comparison.** We measured LC contrast on the
  scans automatically. The group averages matched the published ones, but the two scans of the same
  person didn't agree (ICC 0.06, 14 people). A measure that isn't repeatable can't rank people, so
  it isn't compared with the pupil. The expert-traced values in Clewett et al. (2016) use other
  person numbers, and there is no public key. See `pupilad lc-scan`.
- **Used instead: LC activity.** The authors' table (Lee et al., 2018, https://osf.io/zw8aj/) has
  each person's fMRI signal change in the LC, and their pupil change, during the same detection
  task.
- **Pupil:** change 0.7-2.7 s after the tone (the authors' later window). **LC activity:** mean of
  left and right and of the place conditions.
- **Two tests, Holm-corrected**, Spearman adjusted for age group, two-sided:
  1. *Overall:* average over both tones. Do people with more LC activity have a larger response?
  2. *Arousal:* shock tone minus safe tone. Do people whose LC reacts more to threat also have a
     pupil that does?
- 44 people (27 younger, 17 older), so only a correlation of about 0.42 or more is likely to be found. "Not found"
  would not mean "no link".
- fMRI of the LC is hard: it is about 2 mm wide, so its signal includes its neighbours.

## How the answers will be worded

- p < 0.05 (Holm where stated): "related in this dataset", with the size and interval.
- Otherwise: "no clear relation", with the interval, never "no relation".
- Correlations are between people at one time. They don't show decline, tau or cause.
- The links aren't multiplied or joined into a pupil-to-tau table: they come from different people.

## The figure

One figure of the chain, each link marked **shown**, **partly shown**, **simulated only** or **not
shown**, with its number and dataset. It is made whatever the results are.

## References

- Clewett, D. V., et al. (2016). Neuromelanin marks the spot. *Neurobiology of Aging, 37*, 117-126.
- Lee, T.-H., et al. (2018). Arousal increases neural gain via the locus coeruleus-norepinephrine
  system in younger adults but not in older adults. *Nature Human Behaviour*.
- ds001242: https://openneuro.org/datasets/ds001242
