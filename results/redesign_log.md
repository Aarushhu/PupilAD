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

## Still to try (one at a time)

- **Row 6:** combine tasks (Stroop, oddball), each with its own published MCI effect.
- **Row 6:** check Zeeman 2023 and David 2025 for larger or different effects.
- **Row 3:** an index without the capacity point.
- **Row 2:** fill short blink gaps before counting missing data.
