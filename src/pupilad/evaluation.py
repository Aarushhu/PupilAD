"""Shared evaluation for the Stage 1 rubric rows (ELN: Procedure and Performance Measurement).

The same code scores every model and every design version:

1. A locked, stratified 80/20 split by person (`locked_split`). The 20% test people are set
   aside and scored once, after all design decisions (`evaluate(..., run_test=True)`).
2. Five-fold cross-validation on the 80%, with folds grouped by person so no person's trials are
   in both training and validation (`cross_validated_scores`).
3. A threshold chosen on the cross-validated scores to reach 85% sensitivity, the ELN's triage
   target, then fixed (`threshold_for_sensitivity`). Youden's index (Youden, 1950) is reported
   for comparison.
4. AUC with a 95% bootstrap confidence interval that resamples people (`auc_with_ci`).
5. A shuffled-label (permutation) test of the cross-validated AUC (`permutation_test`). Labels
   are shuffled between people and the whole cross-validation is rerun, which gives the AUC this
   exact procedure reaches by chance (Ojala & Garriga, 2010, J Mach Learn Res 11:1833-1863).
   In small samples with no real signal, cross-validated AUC can fall well below 0.5 (Airola et
   al., 2011, Comput Stat Data Anal 55:1828-1844), so "chance" is the permutation distribution,
   not 0.5 exactly.

Two designs are supported. Between-person (one label per person, e.g. patient vs control): the
split is stratified by label and the permutation test shuffles labels between people.
Within-person (every person has trials of both kinds, e.g. memorize vs listen): the split is by
person without stratification, and the permutation test shuffles labels within each person,
keeping each person's number of trials of each kind. In both, folds keep a person's trials
together.
"""

import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TEST_FRACTION = 0.2  # ELN: participant-level 80/20 split
N_FOLDS = 5  # ELN: five-fold cross-validation grouped by participant
TARGET_SENSITIVITY = 0.85  # ELN: triage threshold
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 200
SEED = 0  # held constant across design versions (ELN: Conditions Held Constant)


def logistic_model():
    """Logistic regression on standardized features: the simple, interpretable default.

    Missing feature values are filled with the training-fold median (no effect when none are
    missing).
    """
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
    )


def person_labels(labels, groups):
    """One label per person; raises if a person has trials with different labels."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    people = np.unique(groups)
    per_person = []
    for person in people:
        values = np.unique(labels[groups == person])
        if len(values) != 1:
            raise ValueError(f"{person} has more than one label; use trial-level folds instead")
        per_person.append(values[0])
    return people, np.array(per_person)


def labels_vary_within_people(labels, groups):
    """True when at least one person has observations with different labels."""
    table = np.unique(np.column_stack([np.asarray(groups).astype(str), np.asarray(labels).astype(str)]), axis=0)
    return len(table) > len(np.unique(np.asarray(groups)))


def locked_split(people, person_y, test_fraction=TEST_FRACTION, seed=SEED):
    """Split of people into development and locked test sets, stratified when `person_y` is given."""
    development, test = train_test_split(
        np.asarray(people), test_size=test_fraction, stratify=person_y, random_state=seed
    )
    return np.sort(development), np.sort(test)


def cross_validated_scores(model, X, y, groups, n_folds=N_FOLDS, seed=SEED):
    """Out-of-fold predicted probabilities, with folds grouped by person and stratified by label."""
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    scores = np.full(len(y), np.nan)
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train, validation in folds.split(X, y, groups):
        fitted = clone(model).fit(X[train], y[train])
        scores[validation] = fitted.predict_proba(X[validation])[:, 1]
    return scores


def auc_with_ci(y, scores, groups=None, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    """AUC and a percentile bootstrap 95% CI. Resamples people when `groups` is given.

    `n_bootstrap=0` skips the CI (auc_ci95 is None), for sweeps that use repeats instead.
    """
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    people = np.unique(groups)
    index_by_person = {person: np.flatnonzero(groups == person) for person in people}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        sample = np.concatenate([index_by_person[p] for p in rng.choice(people, len(people))])
        if len(np.unique(y[sample])) == 2:
            values.append(roc_auc_score(y[sample], scores[sample]))
    return {
        "auc": float(roc_auc_score(y, scores)),
        "auc_ci95": (
            [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            if values
            else None
        ),
    }


def threshold_for_sensitivity(y, scores, target=TARGET_SENSITIVITY):
    """Highest threshold whose sensitivity reaches `target` (keeps specificity as high as possible)."""
    false_positive_rate, true_positive_rate, thresholds = roc_curve(y, scores)
    reaching = np.flatnonzero(true_positive_rate >= target)
    return float(thresholds[reaching[0]])


def youden_threshold(y, scores):
    false_positive_rate, true_positive_rate, thresholds = roc_curve(y, scores)
    best = np.argmax(true_positive_rate - false_positive_rate)
    return float(thresholds[best]), float(true_positive_rate[best] - false_positive_rate[best])


def metrics_at_threshold(y, scores, threshold):
    y, flagged = np.asarray(y).astype(bool), np.asarray(scores) >= threshold
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn, tn = int((~flagged & y).sum()), int((~flagged & ~y).sum())

    def ratio(a, b):
        return float(a / b) if b else float("nan")

    sensitivity, ppv = ratio(tp, tp + fn), ratio(tp, tp + fp)
    return {
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": ratio(tn, tn + fp),
        "ppv": ppv,
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * ppv * sensitivity, ppv + sensitivity),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def shuffle_person_labels(y, groups, rng):
    """Shuffle labels between people, keeping every trial of a person on the same label."""
    people, person_y = person_labels(y, groups)
    shuffled = dict(zip(people, rng.permutation(person_y)))
    return np.array([shuffled[g] for g in groups])


def shuffle_within_people(y, groups, rng):
    """Shuffle labels among each person's own observations."""
    y, groups = np.asarray(y), np.asarray(groups)
    shuffled = y.copy()
    for person in np.unique(groups):
        index = np.flatnonzero(groups == person)
        shuffled[index] = y[rng.permutation(index)]
    return shuffled


def permutation_test(
    model,
    X,
    y,
    groups,
    observed_auc,
    n_permutations=N_PERMUTATIONS,
    seed=SEED,
    within_person=False,
):
    """Chance distribution of the cross-validated AUC and the one-sided p-value of `observed_auc`."""
    rng = np.random.default_rng(seed)
    shuffle = shuffle_within_people if within_person else shuffle_person_labels
    null = []
    for _ in range(n_permutations):
        shuffled = shuffle(y, groups, rng)
        scores = cross_validated_scores(model, X, shuffled, groups, seed=seed)
        null.append(roc_auc_score(shuffled, scores))
    null = np.array(null)
    return {
        "shuffled": "within each person" if within_person else "between people",
        "n_permutations": int(n_permutations),
        "chance_auc_mean": float(null.mean()),
        "chance_auc_2_5_to_97_5": [
            float(np.percentile(null, 2.5)),
            float(np.percentile(null, 97.5)),
        ],
        "p_above_chance": float((np.sum(null >= observed_auc) + 1) / (n_permutations + 1)),
    }


def paired_auc_difference(y, scores_a, scores_b, groups, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    """AUC(a) - AUC(b) on the same observations, with a paired bootstrap over people.

    p is one-sided for "a beats b": the share of bootstrap differences at or below zero, with the
    usual +1 correction.
    """
    y = np.asarray(y)
    scores_a, scores_b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    groups = np.asarray(groups)
    people = np.unique(groups)
    index_by_person = {person: np.flatnonzero(groups == person) for person in people}
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        sample = np.concatenate([index_by_person[p] for p in rng.choice(people, len(people))])
        if len(np.unique(y[sample])) == 2:
            differences.append(
                roc_auc_score(y[sample], scores_a[sample]) - roc_auc_score(y[sample], scores_b[sample])
            )
    differences = np.array(differences)
    return {
        "auc_a": float(roc_auc_score(y, scores_a)),
        "auc_b": float(roc_auc_score(y, scores_b)),
        "difference": float(roc_auc_score(y, scores_a) - roc_auc_score(y, scores_b)),
        "difference_ci95": [
            float(np.percentile(differences, 2.5)),
            float(np.percentile(differences, 97.5)),
        ],
        "p_a_not_better": float((np.sum(differences <= 0) + 1) / (len(differences) + 1)),
        "n_bootstrap": int(len(differences)),
    }


def evaluate(
    X,
    y,
    groups,
    model=None,
    run_test=False,
    seed=SEED,
    n_bootstrap=N_BOOTSTRAP,
    n_permutations=N_PERMUTATIONS,
    test_people=None,
):
    """Development-set cross-validation; the locked test set only when `run_test` is True.

    X, y and groups have one row per observation (a person or a trial); `groups` names the person.
    `test_people` fixes the test people in advance; by default `locked_split` draws them.
    """
    model = logistic_model() if model is None else model
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y).astype(int), np.asarray(groups)
    within = labels_vary_within_people(y, groups)
    if within:
        people, person_y = np.unique(groups), None
    else:
        people, person_y = person_labels(y, groups)
    if test_people is None:
        development, test = locked_split(people, person_y, seed=seed)
    else:
        is_test = np.isin(people, test_people)
        development, test = people[~is_test], people[is_test]
    in_dev = np.isin(groups, development)
    scores = cross_validated_scores(model, X[in_dev], y[in_dev], groups[in_dev], seed=seed)
    threshold = threshold_for_sensitivity(y[in_dev], scores)
    youden, youden_index = youden_threshold(y[in_dev], scores)
    cv_auc = auc_with_ci(y[in_dev], scores, groups[in_dev], n_bootstrap, seed)
    result = {
        "design": "within_person" if within else "between_person",
        "n_people": {"development": int(len(development)), "test": int(len(test))},
        "n_observations": {"development": int(in_dev.sum()), "test": int((~in_dev).sum())},
        "cross_validation": {
            **cv_auc,
            "permutation_test": (
                permutation_test(
                    model,
                    X[in_dev],
                    y[in_dev],
                    groups[in_dev],
                    cv_auc["auc"],
                    n_permutations,
                    seed,
                    within_person=within,
                )
                if n_permutations
                else None
            ),
            "at_85_sensitivity_threshold": metrics_at_threshold(y[in_dev], scores, threshold),
            "youden_index": youden_index,
            "at_youden_threshold": metrics_at_threshold(y[in_dev], scores, youden),
        },
        "test_people": test.tolist(),
        "locked_test": None,
    }
    if run_test:
        fitted = clone(model).fit(X[in_dev], y[in_dev])
        test_scores = fitted.predict_proba(X[~in_dev])[:, 1]
        result["locked_test"] = {
            **auc_with_ci(y[~in_dev], test_scores, groups[~in_dev], n_bootstrap, seed),
            "at_85_sensitivity_threshold": metrics_at_threshold(y[~in_dev], test_scores, threshold),
        }
    return result, scores
