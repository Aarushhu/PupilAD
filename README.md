# PupilAD

**Continuing the work on another laptop? Start with [`docs/continue_here.md`](docs/continue_here.md).
For the whole project on one page, see [`results/goal_map/`](results/goal_map/).**

PupilAD measures how much the pupil widens when a person holds information in working memory.
This is the task-evoked pupillary response. The code turns that response into per-person features.
The long-term aim is a low-cost marker of locus coeruleus function, which changes early in
Alzheimer's disease. **The current results do not support any diagnostic claim**

The repository has three parts:

1. **Analysis of a public dataset.** It cleans pupil recordings from OpenNeuro
   [ds003838](https://openneuro.org/datasets/ds003838) and tests whether pupil size tracks memory
   load.
2. **A task battery app.** It runs five memory and attention tasks on a laptop, phone or iPad while
   the camera records the participant's eyes, then extracts pupil size from the video.
3. **Support tools.** These read Tobii exports and include an LSTM model so far tested only on
   synthetic data. A pupillary light reflex reader is kept for reference but not used.

## Task battery app

| Task                                            | Measures                           |
| ----------------------------------------------- | ---------------------------------- |
| Number Memory (memorize or just watch digits)   | effort for the LC Effort Index     |
| Letter Match (2-back)                           | working memory updating            |
| Number Recall (digit span, forward and reverse) | working memory capacity            |
| Color Clash (Stroop)                            | attention and interference control |
| Animal Sprint (verbal fluency)                  | word retrieval, recorded as audio  |

The app checks camera framing and lighting before each session. Participants answer by tapping or
by using the keyboard, and each task has an optional practice round. The video is recorded in the
browser. After the session the app automatically saves the scores, a pupil-size trace, a
per-trial pupil table and, if a ruler picture was taken, the LC Effort Index. Details, output files and timing accuracy are in [`docs/app.md`](docs/app.md).

## LC Effort Index (LCEI)

The LCEI combines several pupil effort features into one number by comparing each person with a
healthy reference group (normative modeling; Marquand et al., 2016). The code is in
[`src/pupilad/index/lcei.py`](src/pupilad/index/lcei.py).

1. **Baseline-corrected response:** ΔP(t) = P(t) − baseline (Mathôt et al., 2018).
2. **Effort contrast** at each load L: D(L) = response(hard) − response(easy). The contrast is
   memorize − listen for digit span, incongruent − congruent for Stroop and target − standard
   for an oddball task.
3. **Effort curve:** D(L) = β₀ + β₁L + β₂L², fitted to individual trials as a mixed-effects model.
   With only three load levels, a separate curve for each person always fits exactly and is mostly
   noise. The mixed model pulls each person's curve toward the group curve.
4. **Features for each task:**
   - **Low-load effort:** fitted D at the lowest load (Granholm et al., 2017).
   - **Load slope:** dD/dL at the middle load (Kahneman & Beatty, 1966).
   - **Capacity point:** L* = −β₁ / (2β₂), the load at which dilation stops rising (Kremen et al.,
     2019). A curve that never levels off is set to the edge of the tested range and flagged as
     `capacity_censored`.
   - **Efficiency:** (z_accuracy − z_effort) / √2 (Paas & van Merriënboer, 1993).
5. **Normative z-scores:** z = (x − μ) / σ. μ and σ come from a linear regression on the
   reference group, with predictive variance and optional covariates such as age
   (`--covariates age`).
6. **Index:** LCEI = zᵀ S⁻¹ z, where S is the covariance of the reference group's z-scores. The
   features come from the same curve and are correlated, so a plain Σz² would count the same
   deviation more than once. Σz² is still reported as `lcei_sum_sq`. The percentile
   (`reference_percentile`) comes from the Hotelling T² distribution for a new person compared with
   n reference people. The signed z-scores are kept, because squaring hides whether a person shows
   extra effort or a reduced response.
7. **Average effort** (`digit_span_mean_effort`, mm, with a z-score): the mean of
   response(hard) − response(easy). It isn't part of the index. It shows whether effort is higher or
   lower than in healthy people. **Load slope** replaced it as the tau measure on 29 Dec 2026.
8. **Directed index** (`lcei_directed`): the same features and covariance, scored along one direction
   from published studies. Positive = the pupil rises less with load than in healthy people, the
   pattern reported with higher tau and in MCI ([results](results/directed_index/)).

| Command | What it does |
|---|---|
| `make lcei` | Builds the reference from ds003838 and runs a leave-one-out calibration check, writing to `results/lcei/` |
| `python -m pupilad lcei --trials my_trials.csv` | Scores new people against the saved reference. Columns: `subject, task, condition, load, response, correct` |

**ds003838 reference** (`results/lcei/stats.json`): 41 healthy adults, digit span only, so the
index has k = 4 features. The group's effort curve peaks at about 9.2 digits. The leave-one-out
check finds no clear miscalibration: mean LCEI 4.93 against an expected 4.70, and KS test against
uniform p = 0.35. 1 of 41 people (2%) scored above the 95th percentile, where 5% would be expected.
Capacity is at the edge of the tested range for 14 of 41 people (10 still rising at 13 digits, 4
peaking at 5), because three load levels give little room to locate a peak. These results use the
3 s baseline period of the experiment. Earlier versions with a 0.5 s and a 5 s baseline are in
[`results/baseline_0p5s/`](results/baseline_0p5s/) and [`results/baseline_5s/`](results/baseline_5s/).

**Split-half reliability** (ELN rubric row 3, `split_half_reliability` in `results/lcei/stats.json`):
each person's trials are split in two, balanced within every condition and load, and both halves
are scored against the same reference. Spearman–Brown corrected, the LCEI reaches 0.64 for the
odd/even split (Pearson r = 0.47, Spearman ρ = 0.24) and a median of 0.45 over 200 random splits
(middle 95%: 0.06–0.73), below the 0.70 target. Its four features range from 0.35 to 0.65 (random-split
medians). Average effort reaches 0.57 odd/even and 0.65 (random-split median). A few people with high scores drive the odd/even correlation, which is why the
Spearman ρ is much lower. Effort contrasts (memorize minus listen) are less reliable than
the raw dilations reported in `results/literature_comparison.md`, because the subtraction
removes the shared part of each person's signal.

**Limitations:**
- The reference group is 18–25 years old, so it cannot be age-matched to people at risk of MCI.
  Scores for older people are compared with young adults, and the output flags anyone outside
  the reference age range.
- Stroop and oddball are supported in the code, but no reference data exist for them yet.
  Without several load levels, only low-load effort and efficiency can be computed for a task.
- The current task battery has no oddball task.
- The app and `scripts/run_task_battery.py` have a digit task that matches the reference, so their
  sessions can get an LCEI. One session isn't steady enough to judge a person
  ([check](results/battery_check/)), and no full session has been recorded yet.
- The LCEI has not been tested against any diagnosis.

## Load decoding and peak dilation (rubric rows 4 and 7)

`pupilad load-decoding` asks whether the pupil features of a single ds003838 trial tell
memorizing from listening (row 4), and whether they do better than peak dilation alone (row 7).
It uses the shared evaluation code:
- the locked 80/20 split by person (32 development people, 4,054 trials; 9 test people left
  out, fixed in `src/pupilad/ds003838/locked_test_people.json`);
- 5-fold cross-validation grouped by person;
- a CI that resamples people;
- a chance level from shuffling labels within each person.

The main model is logistic regression on the 9 trial features that describe the response.
Baseline diameter (measured after the instruction, so partly anticipation) and data quality
are left out, as decided before the run.

| Model | Cross-validated AUC [95% CI] | Chance | p |
|---|---|---|---|
| Response features (main) | 0.71 [0.68, 0.74] | 0.50 | 0.005 |
| All 11 trial features | 0.71 [0.67, 0.74] | 0.50 | 0.005 |
| Peak dilation alone | 0.59 [0.56, 0.63] | 0.50 | 0.005 |

- **Row 4 is not met.** The AUC of 0.71 is below the 0.80 target, but well above chance and
  similar at 5, 9 and 13 digits (0.69, 0.73, 0.70). At the 85% sensitivity threshold,
  specificity is 0.37.
- **Row 7 is met.** The response features beat peak dilation by 0.12 [0.08, 0.15], paired
  bootstrap p = 0.0005, against a target of 0.05.
- **What drives the model:** the largest standardized coefficients are drift (the pupil keeps
  rising through the sequence), recovery slope and lower variability. Peak dilation adds almost
  nothing once these are in.

**v2 (redesign change 1): multi-trial scoring.** A screening test scores a session, not one
trial. Averaging the same model's out-of-fold scores over sets of trials gives:

| Trials per set | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| AUC | 0.71 | 0.76 | 0.79 | **0.83** [0.78, 0.88] | 0.86 |

Chance is 0.50 for every set size (p = 0.005). Row 4 is met at 5 trials. The set size was
chosen after seeing the curve, which is recorded in [`results/redesign_log.md`](results/redesign_log.md).

**Nonlinear models (redesign change 4):** none beats logistic regression. On the same people,
folds and trials:
- gradient boosting: 0.71 for 1 trial, 0.85 for 5 trials;
- logistic regression on the time course: 0.72 and 0.84;
- a small BiLSTM reading the whole pupil curve: 0.71 and 0.83.

All paired differences from v1 include zero.

Results are in `results/ds003838/row4_load_decoding.json`, `row4_v2_multi_trial.json`, `row4_v2_models.json` and
`row7_vs_peak_dilation.json`.

## Simulated MCI on real recordings (rubric row 6)

`pupilad simulated-mci` adds the MCI change reported by Granholm et al. (2017) to the real
recordings of a random half of the 41 ds003838 people, then runs the unchanged pipeline and
scores the LC Effort Index against the answer key. It repeats this 50 times per profile.

**Nobody in ds003838 has MCI.** These are real recordings with a simulated change.

| Planted change | Median AUC [2.5–97.5%] |
|---|---|
| None | 0.51 [0.33, 0.65] |
| Amnestic MCI, published size (d = 0.46 at low load) | 0.56 [0.30, 0.85] |
| Multi-domain MCI, published size | 0.58 [0.34, 0.78] |
| Amnestic MCI × 2 / × 3 / × 4 | 0.74 / 0.83 / 0.93 |

- **Row 6 (AUC ≥ 0.85) is not met at the published effect size.** That is close to the
  ceiling such a small group difference allows.
- **The method finds larger changes reliably.** It needs about 3–4 times the published change
  to reach 0.85 in most repeats.
- **v2 changes** (redesign log):
  - scoring only the feature the literature predicts lifts amnestic MCI to 0.65;
  - adding the published recall deficit lifts multi-domain MCI to 0.62.

  Neither reaches 0.85.
- Details and assumptions are in [`results/simulated_mci/`](results/simulated_mci/).

## 30 Hz check (rubric row 9)

Webcams record at about 30 Hz. `pupilad preprocess --input-rate-hz 30` keeps every 4th sample of
the ds003838 recordings and runs the unchanged pipeline. On the same people, trials and splits:
- **row 4:** AUC 0.711 → 0.712 for 1 trial, and 0.834 → 0.836 for 5 trials;
- **row 6:** median drop between −0.02 and 0.00 at every planted size.

**Row 9 (drop ≤ 0.05) is met.** The task-evoked pupil response is slow (the pipeline keeps
changes below 4 Hz), so 30 samples a second capture it fully. This checks the sampling rate
only, not webcam image quality. See [`results/sampling_rate/`](results/sampling_rate/).

## Stroop replication (rubric row 1)

`pupilad stroop-preprocess` and `pupilad stroop-replicate` rerun the Ziaka & Protopapas Stroop
study (OSF fxgkd, 42 people, EyeLink 1000 Hz) with this project's cleaning. The contrast is
incongruent vs neutral, each corrected with its letter-scanning baseline.
- **All 9 testable effects replicate.** The Stroop effect is +0.025 / +0.044 / +0.044 mm in
  the single-item, sparse top-to-bottom and sparse left-to-right tasks (p = .004 / .014 / .006;
  published p = .011 / .014 / .006). So do the scanning effect and the decrease over blocks.
- Our block means match the authors' own table at r ≥ 0.996.
- The dense multi-item task can't be rebuilt, because its incongruent raw file isn't in the
  OSF archive.

See [`results/stroop/`](results/stroop/) and the figure `row1_stroop_effect.png` (`pupilad stroop-figure`).

## Oddball replication (rubric row 1)

`pupilad oddball-preprocess` and `pupilad oddball-replicate` rerun the Kim et al. auditory
oddball (OSF xbcr5; 68 young and 66 older adults, EyeLink 1000 Hz) with this project's cleaning.
**The three effects chosen in advance replicate:**
- rare tones dilate more than the standard when people respond (d_z 0.64–0.95, p < .001);
- threat of shock raises passive responses (p = .027; published p = .038);
- older adults respond less to the standard (d = 0.49, p = .009).

Two secondary effects (the overall age effect and threat in the active task) do not replicate.
The data suggest type 2 is the target and type 3 the distractor, which is still to be
confirmed.

Row 6 on this task: the David et al. (2025) Alzheimer's change (d = 0.46) planted in the real
older-adult recordings is detected with median AUC 0.67–0.70 (`pupilad oddball-simulated-ad`).
The 0.85 target is reached at 2–3 times the published change.

See [`results/oddball/`](results/oddball/) and the figure `row1_oddball_responses.png` (`pupilad oddball-figure`).

## Patient data and the simulated tau link

No open dataset has tau and pupil recordings from the same people, so the project uses three
separate checks ([plan](docs/plan_tau_pupil.md)):

| Check | Result |
|---|---|
| Mild Alzheimer's vs healthy, 24 each ([results](results/patient_pilot_ad/)) | AUC 0.82 [0.68, 0.93], partly met; the groups were tested in different places |
| Our cleaning on people with MCI ([results](results/mci_oddball/)) | both tests met; no healthy group, so not MCI vs healthy |
| **Simulated** tau + pupil study ([results](results/tau_pupil_sim/)) | 100 people enough for a medium link, 800 for a weak one |

The tau link is assumed, not measured. The pupil is a screening signal, not a diagnosis.

## One model on five datasets

378 people from digit span, N-back, two oddball tasks and Stroop, split into 300 for training and 78
for testing. In cross-validation on the 300, one model tells harder from easier trials with a mean
AUC of 0.71 [0.69, 0.74] for the average of 5 trials: above chance, under the 0.80 goal. The 78 test
people are still locked. See [`results/combined/`](results/combined/).

## Explainability (rubric row 8)

`pupilad shap` explains the row 4 memorize-vs-listen models with SHAP. Each development trial
is explained by the fold model that never saw that person, and the locked test people aren't
used. The models get all 11 trial features, so the three that are not effort (baseline size,
data quality and eye asymmetry) have a chance to rank high. Which features count as effort was
fixed before the run.

| Model | Top 3 by mean \|SHAP\| |
|---|---|
| Logistic regression | drift, trough, recovery slope |
| Gradient boosting | drift, recovery slope, cv |

**Row 8 (effort features in the top 3) is met for both models.** Baseline ranks 5th–6th and
data quality last. Signs of single features shouldn't be over-read, because several overlap
(peak dilation, area and trough move together). See [`results/shap/`](results/shap/).

## Stage 2 on synthetic data (rubric rows 10–12)

The ADNI approval is not on record, so `pupilad stage2-synthetic` runs the Stage 2 method on
1,200 made-up people. They have confounded intervention reports and planted effects on
pTau217 change. The method is a causal forest (EconML) with an overlap check, a balance check
and a 10-seed stability check. **Rows 10 (SMD < 0.1), 11 (≥ 50 per arm) and 12 (r ≥ 0.80)
are met on this synthetic data.** The rare intervention is correctly sent to published effect
sizes. Every CI covers its planted effect, and the no-effect placebo comes out null. These
are not estimates for real interventions. See
[`results/stage2_synthetic/`](results/stage2_synthetic/).

`pupilad stage2-adni` runs the same method on real ADNI data. No planned intervention had enough
people, and balance was not met, so the synthetic result does not carry over. See
[`results/stage2_adni/`](results/stage2_adni/).

## Synthetic verification (rubric row 5)

The real datasets have only healthy people, so a made-up dataset with a planted effect checks
that the pipeline finds a real difference and doesn't invent one. `pupilad synthetic-digitspan`
writes 80 computer-generated people in the ds003838 file layout. Half of them get extra low-load
effort of a chosen Cohen's d, and the answer key is kept in a separate file the pipeline never
reads. The unchanged pipeline runs on the files, then `pupilad synthetic-score` checks the result
against the answer key.

| Planted effect | AUC [95% CI] | Chance AUC | p |
|---|---|---|---|
| none (d = 0) | 0.22 [0.10, 0.35] | 0.49 | 1.0 |
| d = 0.8 | 0.67 [0.52, 0.81] | 0.48 | 0.03 |
| d = 2.0 | 0.80 [0.67, 0.91] | 0.48 | 0.005 |

The pipeline finds nothing when nothing is planted and finds both planted effects. It does not
reach the 0.95 target. Details, including why the d = 0 AUC is below 0.5, are in
[`results/synthetic_digit_span/`](results/synthetic_digit_span/).

A sweep of 480 cohorts (d = 0 to 4; 40, 80 and 160 people per group; 20 repeats each) shows
where the target is reached. The median AUC is 0.87–0.89 at d = 2, 0.95–0.96 at d = 3 and 0.99
at d = 4. Sample size narrows the spread but barely moves the median, because each person's
measured effort carries trial-to-trial noise. The sweep uses a fast mode checked against the
full pipeline; see [`results/synthetic_sweep/`](results/synthetic_sweep/).

## Where everything is


1. [`results/literature_comparison.md`](results/literature_comparison.md): the main results, with a
   short "Bottom line" at the start and a section on what they cannot show.
2. [`results/ds003838/`](results/ds003838/): the figures, and `stats.json` with every statistic.
3. [`docs/methods_ds003838.md`](docs/methods_ds003838.md): data, preprocessing, features and
   statistics, with all parameters.
4. [`src/pupilad/ds003838/`](src/pupilad/ds003838/): the code behind those results. Start with
   `preprocess.py`, then `features.py`, then `validate.py`.
5. [`docs/app.md`](docs/app.md), then [`src/pupilad/app/`](src/pupilad/app/): how the task battery
   app works and the code behind it.



### File map

```
README.md                  this overview and map
Makefile                   shortcuts for each analysis step
pyproject.toml             package definition
requirements.txt           pinned versions for the analysis
requirements-app.txt       packages for the task battery app
requirements-battery.txt   pinned versions for the PsychoPy task battery
start_app.bat              start the app on a Windows computer
start_app_phone.bat        start the app for phones and tablets on the same Wi-Fi

docs/
  methods_ds003838.md      data, preprocessing, features and statistics
  app.md                   using the app, output files, timing, privacy and consent

results/
  literature_comparison.md write-up of results against published studies
  ds003838/                stats.json, the three figures and the quality-control tables
  baseline_0p5s/           earlier results with the 0.5 s baseline
  baseline_5s/             earlier results with the 5 s baseline
  synthetic/               saved LSTM recovery runs on synthetic data only
  synthetic_digit_span/    planted-effect test (rubric row 5): answer keys, checksums, scores
  synthetic_sweep/         effect size x sample size sweep for row 5, fast-mode check
  simulated_mci/           row 6: simulated MCI on real ds003838 recordings
  redesign_log.md          every v1 -> v2 change, with before and after
  scorecard.md             rubric rows 1-12: target, v1, now, status
  scorecard.png            poster figure of the scorecard (pupilad scorecard-figure)
  patient_pilot_ad/        pilot on real patients: mild Alzheimer's vs healthy (patient-pilot)
  mci_oddball/             pipeline check on 67 people with MCI (mci-oddball)
  tau_pupil_sim/           SIMULATED tau + pupil study: study size needed (tau-pupil-*)
  sampling_rate/           row 9: 30 Hz vs 120 Hz on the same recordings
  stroop/                  row 1: Stroop replication (Ziaka & Protopapas, OSF fxgkd)
  oddball/                 row 1: oddball replication (Kim et al., OSF xbcr5)
  shap/                    row 8: SHAP ranking of the row 4 models, figure
  stage2_synthetic/        rows 10-12: causal forest on made-up people with planted effects
  lcei/                    LC Effort Index reference (ds003838) and calibration
  battery_check/           battery session to index, checked on real recordings (battery-check)

src/pupilad/
  __main__.py              command-line entry point (python -m pupilad <step>)
  paths.py                 data and results locations
  preprocessing.py         shared cleaning steps for every pipeline, with sources
  pupil_features.py        the 12 pupil features
  signal.py                artifact masks, gap interpolation, low-pass filter
  stats.py                 effect sizes, bootstrap intervals, Holm correction,
                           repeated-measures correlation
  evaluation.py            shared model evaluation: locked split, grouped CV, AUC, threshold,
                           shuffled-label test
  ds003838/                public dataset analysis (all real-data results come from here)
    download.py            fetch pupil, events and behaviour files
    events.py              decode event labels into trials, conditions and digits
    loaders.py             read raw and derived files
    preprocess.py          clean, resample and epoch each participant
    quality.py             quality-control table
    features.py            inclusion rules and per-person features
    pupil_features.py      the 12 features for each trial and person
    validate.py            statistics, written to stats.json
    split.py               the 9 pinned test people, in locked_test_people.json
    load_decoding.py       rows 4 and 7: memorize vs listen, vs peak dilation (load-decoding)
    simulated_mci.py       row 6: simulated MCI on real recordings (simulated-mci)
    model_comparison.py    row 4: nonlinear and time-course models (model-comparison)
    sampling_rate.py       row 9: 30 Hz vs 120 Hz (sampling-rate)
    figures.py             the three result figures
  explain/                 row 8: SHAP (shap)
  stage2/                  rows 10-12: synthetic Stage 2 (stage2-synthetic)
  stroop/                  row 1: Stroop loader, cleaning and replication
  oddball/                 row 1: auditory oddball loader, cleaning and replication

  app/                     task battery app
    server.py              web server, sessions, saved files, automatic analysis
    scoring.py             task score summaries
    checks.py              camera check on a single frame
    recording.py           convert the browser recording to video and frame timestamps
    tls.py                 HTTPS certificate for phones and tablets

    static/                browser side
      index.html, app.css  page and styling
      app.js               screens and session flow
      battery.js           the five tasks and their settings
      media.js             camera, microphone, recording and upload
      chart.js             pupil trace chart on the Results tab

  webcam/
    pupil_detector.py      OpenCV pupil detection for one video frame
    video_extraction.py    pupil trace from a recorded session video
    trial_table.py         combine a pupil trace with task logs
    column_map.json        column settings for webcam data

  tobii/
    ingest.py              features from Tobii Pro Lab exports
    synthetic.py           synthetic Tobii-style export generator

  plr/
    ingest.py              pupillary light reflex features (not used)

  synthetic/
    digit_span.py          computer-generated recordings with a planted effect
                           (synthetic-digitspan)
    score.py               score a synthetic cohort against its answer key (synthetic-score)
    sweep.py               fast-mode effect size x sample size sweep (synthetic-sweep)

  index/
    lcei.py                LC Effort Index: effort curves, normative z-scores, combined index

  model/
    lstm.py                LSTM definition and score-to-risk-tier mapping
    nonlinear.py           gradient boosting, time-course BiLSTM, normative Isolation Forest

  validation/
    benchmarks.py          published reference values and ADNI CSF summary
    lc_score.py            sanity checks on task pupil features (lc-check)
    synthetic_recovery.py  LSTM recovery experiment on synthetic data (train)

scripts/
  run_task_battery.py      older PsychoPy task battery (separate environment)
  webcam_task_session.py   webcam task session with live pupil recording
  download_ds003838.sh     wrapper around the download step

tests/
  test_signal.py           signal cleaning helpers
  test_preprocessing.py    shared cleaning steps in all three pipelines, quality table
  test_ds003838_preprocess.py  event parsing, eye cleaning, trial epoching
  test_load_slope.py       load-slope features, statistics, risk tiers
  test_app.py              app sessions, scoring, uploads, access key
  test_lcei.py             LC Effort Index equations and normative scoring

notebooks/
  01_adni_exploration.ipynb  ADNI exploration (needs ADNI data access)

data/                      local only, gitignored
  ds003838/                raw/, slim/ and derived/ analysis files
  adni/                    ADNI tables, not redistributable
  task_battery_logs/       session files from the app and the PsychoPy battery
  webcam_pilot/            local webcam pilot data
  app_certificate/         certificate created for phone and tablet mode

