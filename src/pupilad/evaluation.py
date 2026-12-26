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
"""

import numpy as np
from sklearn.base import clone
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
    """Logistic regression on standardized features: the simple, interpretable default."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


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


def locked_split(people, person_y, test_fraction=TEST_FRACTION, seed=SEED):
    """Stratified split of people into development and locked test sets."""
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


def permutation_test(model, X, y, groups, observed_auc, n_permutations=N_PERMUTATIONS, seed=SEED):
    """Chance distribution of the cross-validated AUC and the one-sided p-value of `observed_auc`."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_permutations):
        shuffled = shuffle_person_labels(y, groups, rng)
        scores = cross_validated_scores(model, X, shuffled, groups, seed=seed)
        null.append(roc_auc_score(shuffled, scores))
    null = np.array(null)
    return {
        "n_permutations": int(n_permutations),
        "chance_auc_mean": float(null.mean()),
        "chance_auc_2_5_to_97_5": [
            float(np.percentile(null, 2.5)),
            float(np.percentile(null, 97.5)),
        ],
        "p_above_chance": float((np.sum(null >= observed_auc) + 1) / (n_permutations + 1)),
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
):
    """Development-set cross-validation; the locked test set only when `run_test` is True.

    X, y and groups have one row per observation (a person or a trial); `groups` names the person.
    """
    model = logistic_model() if model is None else model
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y).astype(int), np.asarray(groups)
    people, person_y = person_labels(y, groups)
    development, test = locked_split(people, person_y, seed=seed)
    in_dev = np.isin(groups, development)
    scores = cross_validated_scores(model, X[in_dev], y[in_dev], groups[in_dev], seed=seed)
    threshold = threshold_for_sensitivity(y[in_dev], scores)
    youden, youden_index = youden_threshold(y[in_dev], scores)
    cv_auc = auc_with_ci(y[in_dev], scores, groups[in_dev], n_bootstrap, seed)
    result = {
        "n_people": {"development": int(len(development)), "test": int(len(test))},
        "cross_validation": {
            **cv_auc,
            "permutation_test": (
                permutation_test(
                    model, X[in_dev], y[in_dev], groups[in_dev], cv_auc["auc"], n_permutations, seed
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
