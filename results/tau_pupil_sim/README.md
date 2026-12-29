# Simulated: could a study find a tau-pupil link?

Step 4 of the [analysis plan](../../docs/analysis_plan_tau_pupil.md). **Every person here is made
up, and the tau-pupil link is assumed.** No open dataset has both measures in the same person, so
this can't show that the link exists. It shows whether our analysis would find one, and how many
people a real study would need. Rules and code (`d76b7f0`) were committed before running.

![Simulated power](simulated_power.png)

## Main result: all checks passed

| Check | Result | Rule | |
|---|---|---|---|
| No link: false alarms | 5.4-6.3% across the 5 sample sizes | 3.6-6.4% each | ✅ |
| Medium link, 800 people: size of the estimate | 0.8% too large | within 20% | ✅ |

| Assumed link | Smallest tested study with 80% power |
|---|---|
| Weak (0.1) | 800 people (80.1%, so only just) |
| Medium (0.3) | 100 people (85%) |
| Strong (0.5) | 50 people (95%) |

Sizes tested: 50, 100, 200, 400 and 800 people, with 1,000 simulated studies each.

- **False alarms, extra check (not in the plan):** the five rates average 5.7%, a little above 5%.
  60,000 more studies with no link gave 4.9% (50 people) and 5.0% (200 people), so this was chance.
- **Adjusting for diagnosis is essential.** Tau and the pupil both change with diagnosis, so with
  no link at all a plain correlation still "finds" one in 23% of 200-person studies (82% with the
  larger step 2 gap).

## Whole pipeline: the LC Effort Index misses the link

Simulated recordings of 200 people go through the pipeline (about 170 pass quality control), and
its output replaces the pupil rise. Share of 50 studies that find the link (each share is good to
about ±14 points):

| Assumed link | Pupil rise itself | Mean effort | Low-load effort | **LC Effort Index** |
|---|---|---|---|---|
| None | 4% | 4% / 4% | 2% / 2% | 8% / 8% |
| Weak | 32% | 28% / 22% | 26% / 18% | 10% / 8% |
| Medium | 100% | 98% / 88% | 98% / 76% | **4% / 2%** |
| Strong | 100% | 100% / 100% | 100% / 98% | **14% / 8%** |

First number: the planned version. Second: rescaled to the smaller spread seen in ds003838.

- **The pipeline carries the signal:** mean and low-load effort find medium and strong links.
- **The LC Effort Index doesn't, even when the link is strong.** It measures how *unusual* a
  response is, not whether it is larger or smaller, so people with high and low effort both
  score high. Its correlation with the true rise is about -0.1.
- **Updated 29 Dec 2026:** load slope replaced average effort; see [`directed_index/`](../directed_index/).
- **Decision (28 Dec 2026, after seeing this):** a tau analysis uses **average effort** ("mean
  effort" above). The LC Effort Index stays the screening score. See the
  [redesign log](../redesign_log.md).

**Fast mode vs full recordings.** To save computing time, these studies skip the 120 Hz samples
(logged in the plan before running). Two studies were also run as full recordings and gave the same
answers: no link found when none was planted; a strong link found by both signed measures and missed
by the index. Per-person agreement was r = 0.98-0.99 for the signed measures and 0.62-0.73 for the
index, which fits its low reliability (row 3).

## Digit span check (exploratory, 200 people)

| Assumed link | Found, adjusting for span | Found, ignoring span |
|---|---|---|
| None | 6.2% | **20.5%** (false alarms) |
| Weak | 28% | 3% |
| Medium | 99% | 75% |
| Strong | 100% | 100% |

If span is related to both sides, a study must measure it and adjust for it. The slopes are rough.
In the 149 ADNI people with a digit span, a *longer* span went with slightly *higher* tau
(0.13 per digit [0.02, 0.24]). That is the opposite of what we'd expect, in a small early subset,
so don't quote it as a finding.

## Where the inputs come from

| Input | Source |
|---|---|
| Tau, MMSE, age and diagnosis mix | 1,100 ADNI people (589 cognitively normal, 325 MCI, 186 dementia); group summaries only |
| Spread of the pupil rise, MMSE slope | El Haj et al. (2022), 24 mild AD and 24 healthy |
| AD vs healthy gap | d = 0.46 (David et al., 2025); larger version from step 2 (clinic/university warning) |
| MCI halfway; strength of the link | **assumptions** |

## Limits

- The study sizes hold only if the real link is as strong as assumed, and for the pupil rise **as
  measured**. A noisier measure needs more people.
- Tau, pupil, age and MMSE are drawn from bell curves. Real data are messier.
- Tau and the pupil are assumed to be measured at about the same time.

## Files and rerun

`tau_side.json`, `pupil_side.json` (inputs), `power.json`, `pipeline.json`,
`pipeline_full_traces.json`. The first command needs ADNI and the El Haj file; the others don't.

```bash
pupilad tau-pupil-inputs --adni <ADNI folder> --patients <El Haj xlsx>
pupilad tau-pupil-power
pupilad tau-pupil-pipeline fast
pupilad tau-pupil-figure
```
