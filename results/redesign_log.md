# Redesign log (v1 → v2)

The ELN requires every design change after v1 to be recorded. For each one, the log shows the
v1 result, the cause, the single change made, and the v2 result.

**Rules**
- One change at a time.
- Each change is kept in the code next to v1, so both can be rerun.
- v1 results are kept and reported alongside v2.
- The 9 locked test people (ds003838) are not used until v2 is final. They are scored once, at
  the end.
- Changes are decided on the development people only.

| # | Date | Row | v1 result | Cause | Change | v2 result | Met? |
|---|---|---|---|---|---|---|---|
| 1 | 26 Dec 2026 | 4 Load decoding (AUC ≥ 0.80) | 0.71 [0.68, 0.74], one trial at a time (`94b3cef`) | One trial is 2–3 s of a noisy signal | Score sets of trials: average the unchanged model's out-of-fold scores over k trials of the same person and condition | **k = 5: 0.83 [0.78, 0.88]**, chance 0.50, p = 0.005. Curve: k = 1, 2, 3, 5, 10 → 0.71, 0.76, 0.79, 0.83, 0.86 | Yes at k = 5 (CI lower bound 0.78) |
| 2 | 26 Dec 2026 | 6 Simulated MCI (AUC ≥ 0.85) | 0.56 amnestic, 0.58 multi-domain; 4 index features (`b06615a`) | 3 of the 4 features carry no planted change and add noise | Score only the feature the literature predicts: low-load effort for amnestic MCI, load slope for multi-domain MCI | Amnestic: **0.65** (paired median gain +0.04, better in 66% of draws). Multi-domain: 0.52 (no gain) | No |
| 3 | 26 Dec 2026 | 6 Simulated MCI (AUC ≥ 0.85) | as above | One measure with d ≈ 0.46 caps the AUC near 0.63 | Add behaviour: patients also recall fewer digits (Granholm 2017 Table 1: d = 0.16 amnestic, 0.69 multi-domain); model gets the 4 index features plus recall accuracy | Amnestic: 0.58 (+0.02). Multi-domain: **0.62** (+0.03, better in 64% of draws); behaviour alone 0.65 | No |
| 4 | 26 Dec 2026 | 4 Load decoding | 0.71 (1 trial), 0.83 (5 trials), logistic regression | A linear model on 9 summary numbers may miss patterns | Nonlinear and time-course models: gradient boosting (same features), logistic regression on 1 s bins of the time course, a small BiLSTM on the whole time course | Gradient boosting 0.711 / 0.847; time-course logistic 0.715 / 0.844; BiLSTM 0.708 / 0.834 (1 / 5 trials). Paired differences from v1: −0.001 to +0.006, all CIs include 0 | No gain; keep logistic regression |
| 5 | 26 Dec 2026 | 6 Simulated MCI | 0.56 / 0.58 | A screening tool compares people with a healthy reference, not with labelled patients | Normative Isolation Forest: fitted on the training fold's healthy people only, flags unusual people | 0.54 / 0.54 (lower than v1 in about 6 of 10 draws) | No gain; keep v1 |
| 6 | 26 Dec 2026 | 10–12 Stage 2 (synthetic) | 400 trees: row 12 median r 0.69–0.95, not met for 3 of 5; atomoxetine analysed with 38% of people inside the overlap range (SMD 0.49) | Monte Carlo noise in a small forest; the 50-per-arm rule was only checked before trimming | 2,000 trees; the 50-per-arm rule also applied after overlap trimming | Rows 10 and 12 met for the 4 interventions analysed (SMD ≤ 0.08, r 0.88–0.97); atomoxetine routed to published effects | Yes (synthetic) |
| 7 | 26 Dec 2026 | 6 Simulated AD on the oddball | 0.70 at the published size (drop planted in active responses only) | Untouched passive responses give the model a within-person reference real patients may not have | Conservative variant: lower all 6 responses | 0.67 (×2: 0.83, ×3: 0.89) | No |

## Notes on each change

**1. Multi-trial scoring (row 4)**
- **Why it's reasonable:** a screening test scores a session, not a single 2–3 s trial.
- **How it was kept fair:**
  - The model is not retrained; each person is scored by a model that never saw them.
  - The permutation test reruns the whole procedure, including the averaging.
- **How k = 5 was chosen:** after seeing the curve. The full curve is reported, and k = 5 is
  the smallest set that clears 0.80.
- **Results:** `results/ds003838/row4_v2_multi_trial.json`.

**2 and 3. Targeted feature, and pupil plus behaviour (row 6)**
- **Fairness:** both run on the same 50 random patient draws per profile as v1, so every
  comparison is paired. v1 reproduces exactly on those draws.
- **Null runs:** 50 draws with no planted change give a median AUC of 0.44–0.50 depending on
  the model. Single-feature models sit lowest, from cross-validation "anti-learning" in small
  samples.
- **What the results show:**
  - Each change helps the profile it targets, a little. Neither comes near 0.85.
  - At published MCI effect sizes, the information in one 30-minute digit span session is the
    limit, not the model.
  - For multi-domain MCI, recall accuracy alone (0.65) beats pupil plus behaviour (0.62): the
    pupil features add noise there.
- **Caveat:** Granholm et al. used digit span among the tests that define MCI, so the
  behavioural gap is partly built into their groups.
- **Results:** `results/simulated_mci/v2_summary.csv` and `v2_runs.csv`.

**4. Nonlinear and time-course models (row 4)**
- **Setup:** all models use the same 32 development people, the same folds and the same trial
  sets as v1. Gradient boosting and the BiLSTM settings were fixed in advance (shallow trees;
  16 hidden units, 20 epochs).
- **Result:** reading the whole pupil curve gives the same answer as 9 summary numbers, so the
  summary features already capture what separates memorizing from listening.
- **Limits of the BiLSTM result:** it took 56 minutes on CPU, so it has no permutation test, and
  its CI uses 200 bootstrap resamples. Results: `results/ds003838/row4_v2_models.json`.

**5. Isolation Forest (row 6)**
- **Why it was tried:** a normative model is the realistic screening design.
- **Result:** with 16 healthy training people per fold and a small one-directional change, it
  does worse than the classifier. Results: `results/simulated_mci/v2_summary.csv`.

## Checks that are not redesigns

- **Row 9 (30 Hz):** the v1 and v2 models rerun on the same recordings at a quarter of the
  sampling rate show no drop (row 4: −0.001; row 6: −0.02 to 0.00). See
  `results/sampling_rate/`.

## Still to try (one at a time)

- **Row 2:** fill short blink gaps before counting missing data, or a 50% missing-data limit
  with a written reason. Waiting on Aarush's decision.
- **Row 3:** the plain mean of the 4 z features instead of the Mahalanobis index (checked: 0.78
  odd/even, 0.59 random median vs 0.64 / 0.45). Waiting on Aarush's decision.
- Done 26 Dec: Zeeman 2023 and David 2025 checked (no larger effect; David's AD change used for
  the oddball profile, change 7). Combining tasks per person isn't possible, because each
  dataset has different people.

## Stage 2 synthetic: forest size and the overlap count (26 Dec 2026)

- **Before:** CausalForestDML with 400 trees. Row 12 per-person stability: median r 0.69–0.95,
  not met for cognitive training, atomoxetine and placebo. Atomoxetine was analysed with 38% of
  people inside the overlap range, and balance failed (max SMD 0.49).
- **Change:** 2,000 trees. The 50-per-arm rule (row 11) is also applied after overlap trimming.
- **After:** rows 10 and 12 met for all 4 interventions analysed. Atomoxetine is routed to
  published effect sizes (32 treated inside the overlap range).
- Synthetic data only; made after seeing the first run, so it is logged here.

## Row 6 oddball AD profile: conservative variant (26 Dec 2026)

- **Before:** the David 2025 change (d = 0.46) was planted in the active-task responses only.
  Median AUC at the published size was 0.70.
- **Why change:** the untouched passive responses give the model a within-person reference
  that real AD patients may not have, if AD lowers every pupil response.
- **Change:** added an "all tones" variant that lowers all 6 responses. Both are reported.
- **After:** 0.67 at the published size (0.83 at ×2, 0.89 at ×3). Row 6 is still not met at
  the published size.

## Locked test people pinned (27 Dec 2026)

- **Problem:** `locked_split` drew the 9 test people from whoever passed quality control, so a
  different set of people gave a different 9.
- **What it affected:** one secondary result. The row 9 run of 30 Hz data on its own quality
  control (43 people) left out a different 9, so 7 of the locked people were scored there. No
  design choice used that number. Rows 4, 7, 8 and the main row 9 comparison always left out the
  same 9.
- **Fix:** the original 9 are saved in `src/pupilad/ds003838/locked_test_people.json` and used for
  every ds003838 model.
- **After:** that secondary result is 0.707 for 1 trial (was 0.704) and 0.822 for 5 trials
  (unchanged). Rows 4, 7 and the main row 9 comparison were rerun and are identical.
- **What the locked test can claim:** the 9 were never scored by the 120 Hz row 4 and 7 models,
  which are the ones the test will use. They
  **are** in the group results: the quality-control rules, the 3 s baseline choice, the LC Effort
  Index reference (all 41 people) and the healthy group of row 6. So the locked test covers rows 4
  and 7 only, and it isn't a fully untouched dataset.

## Patient pilots and the tau + pupil simulation (27 Dec 2026)

No measure, test or pass rule changed after scoring. Changes made **before** scoring are in the
[analysis plan](../docs/analysis_plan_tau_pupil.md). The main ones:

- **MCI recordings:** baseline 0.2 s instead of 0.5 s, because the shared file has no more. Each
  session is cleaned as one recording.
- **Simulation:** 200 whole-pipeline studies in fast mode instead of full recordings (about 75
  hours), with two full-recording studies as a check.
- **Added after seeing results:** 60,000 extra no-link studies, because the false-alarm rates
  averaged 5.7%. They gave 4.9-5.0%. The planned result is unchanged.
- **Open for Aarush, not changed:** the LC Effort Index has no sign, so it misses a simulated tau
  link that signed effort finds.

## Average effort added as the tau measure (28 Dec 2026)

- **Before:** the LC Effort Index was the only score planned for the tau analysis.
- **Why change:** the index has no direction. It is high for both unusually large and unusually
  small responses, so in the simulation it missed even a strong tau link (found in 8-14% of
  200-person studies). Average effort, which has a direction, found it in all of them.
- **Change:** any tau analysis uses **average effort** (the mean hard-minus-easy pupil response,
  mm). `pupilad lcei` now reports it, with a z-score, next to the index.
- **Chosen after seeing the simulation**, not real tau results: no dataset here has both tau and
  the pupil. The simulation's planned result, with the index, is kept.
- **Not changed:** the LC Effort Index, its features and its role as the main screening score. All
  its values were recomputed and are identical. No rubric row changes.
- **Its own weakness:** average effort's split-half reliability is 0.57 odd/even and a median of
  0.65 over 200 random splits. That is under the 0.70 bar set for the index, though its median is
  higher than the index's 0.45.

## One model on five datasets (28 Dec 2026)

- **Why:** 9 digit span test people are too few for a steady AUC curve.
- **Change:** a new analysis trains one model on five public datasets, 300 people for training and
  78 for testing. The question is wider: harder vs easier trials, not only memorize vs listen.
- **Changed before scoring:** the N-back uses both eyes and its authors' 100-trial rule, after the
  first rules kept only 72 people (now 127). This was decided from recording quality only.
- **Result on the training people:** mean AUC 0.71 [0.69, 0.74] for 5 trials. Above chance, under
  the 0.80 goal. See [`combined/`](combined/).
- **Not changed:** row 4 stays 0.831 with its own features. The 9 locked people are still unscored,
  and are part of the 78. Nothing was changed after the scores were seen.

## Longer vs shorter digit lists (28 Dec 2026)

- **Why:** a second digit span dataset (ds008302) with 117 usable people. It has no listening
  condition, so it tests list length instead.
- **Changed before scoring:** one person with no pupil size in mm was left out.
- **Result on the 93 training people:** AUC 0.62 [0.58, 0.66] for 5 lists. Above chance, under the
  0.80 goal. The memorize-vs-listen model scored 0.46, so it doesn't follow list length. See
  [`list_length/`](list_length/).
- **Added after scoring:** the direction of the pupil measures, marked exploratory.
- **Not changed:** row 4 and all other results. The 24 test people are still unscored.

## Pupil vs memory and LC activity (28 Dec 2026)

- **Why:** the project's chain runs from pupil to ability to tau, and the first link between people
  hadn't been tested.
- **Changed before scoring:** LC scans were replaced by LC activity, because our scan measure
  wasn't repeatable (ICC 0.06).
- **Result:** no clear relation with memory in the main test (+0.14, 84 people); a relation in two
  smaller datasets (+0.39 and +0.35). No clear relation with LC activity (-0.17, 44 people). See
  [`pupil_link/`](pupil_link/).
- **Not changed:** no rubric row. The locked test people weren't used.

## A direction for the LC Effort Index (29 Dec 2026)

- **Why:** the index missed even a strong simulated tau link, because it has no direction. Festa et
  al. (2026) report a flatter pupil rise with higher p-tau217.
- **Changed before scoring:** a directed index next to the old one, with the direction taken from
  published studies. **Load slope replaces average effort as the tau measure.**
- **Changed after the first run:** the no-change control for simulated MCI now uses the same draws,
  as the plan says.
- **Result:** finds the published link in 92% of simulated 200-person studies (old index 12%). Rows
  3 and 6 stay short. See [`directed_index/`](directed_index/).
- **Not changed:** the old index, every earlier result, and the count of 7 of 12 rows. No locked
  test people were scored.

## Task battery matched to the index (29 Dec 2026)

- **Why:** the battery had no "just watch" lists and used 3-9 digits, so no session could get an LC
  Effort Index.
- **Change:** a Number Memory task (memorize vs just watch; 5, 9 and 13 digits; 4 lists of each) in
  `scripts/run_task_battery.py`, and `pupilad battery-score`. The other tasks are kept. N-back letters
  now stay on schedule after a key press.
- **Result:** real recordings at 30 Hz give the same scores as the ds003838 pipeline (r = 0.97-0.99).
  One short session isn't reliable for one person. See [`battery_check/`](battery_check/).
- **Changed after a first run:** the digit timing rule, because it dropped nearly every real list.
- **Not changed:** the index, its healthy group, all rubric rows (7 of 12) and the browser app. The
  locked test wasn't run.

## Simulated combined flag: task scores plus pupil (29 Dec 2026)

- **Why:** Aarush decided that the final flag uses the pupil, task scores and clinical variables together.
- **Result:** simulated, no gain for MCI in the main setting (0.800 to 0.800). See
  [`combined_flag/`](combined_flag/).
- **Noticed after scoring:** the main setting is close to the point of zero gain, and high assumed overlap
  gives a gain even with no pupil change. Both are reported; nothing was rerun or changed.
- **Not changed:** no rubric row. The 598 locked ADNI people weren't used.

## Superdataset and two networks (29 Dec 2026)

- **Why:** more people for training and validation, with no invented or matched data.
- **What:** one table with a row per person (2,871 people), one with a row per pupil trial (80,377 trials,
  393 people), and two networks. Five folds by person, with early stopping.
- **Effort, mean AUC of five datasets, 5 trials:** network 0.778 [0.755, 0.798], one shared simple model
  0.716, one simple model per task 0.772. Under the 0.80 goal.
- **Flag, MCI or dementia vs normal, ADNI task scores with no pupil data:** network 0.859 [0.845, 0.873],
  simple model 0.854.
- **Mild AD vs healthy, El Haj (48 people):** network 0.877 with the pupil and 0.856 without; simple model
  0.873.
- **Decision, flag:** the simple model stays. The network gained 0.004 [0.001, 0.008], and the rule was 0.01.
- **Decision, effort:** the network beats one shared model (+0.062 [0.045, 0.081]) but not one model per task
  (+0.006 [-0.002, 0.015]).
- **No gain from more visits:** 0.859 with every ADNI visit, 0.860 with one per person.
- **No clear gain from the pupil in El Haj:** +0.021 [-0.036, 0.080].
- **Correction:** the first n-back score used `acc_corrected`, which has key presses logged one trial late.
  The authors' `hit` and `fa` are used now. Nothing else in this repo uses `acc_corrected`.
- **Timing:** the plan was written before training, but the first training runs were on 29 Dec in a Claude
  chat and in Colab, before this commit. The commit date doesn't prove that the plan came first.
- **Not changed:** no rubric row, and the count of 7 of 12. Every locked test person is still unscored.
  Plan: [`analysis_plan_superdataset.md`](../docs/analysis_plan_superdataset.md). Results:
  [`superdataset/`](superdataset/).
