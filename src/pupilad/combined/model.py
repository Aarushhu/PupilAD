"""Train and score one model on five datasets. Rules: docs/analysis_plan_combined.md.

`pupilad combined-score` scores the training people by cross-validation. `--run-test` scores the
locked test people and is meant to be used once.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

from pupilad.combined.features import FEATURES, keep_good_people, standardise_within_person
from pupilad.ds003838.load_decoding import trial_blocks
from pupilad.ds003838.split import LOCKED_TEST_PEOPLE
from pupilad.evaluation import N_FOLDS, SEED, TEST_FRACTION, shuffle_within_people
from pupilad.paths import COMBINED_RESULTS

DATASETS = ("digit_span", "nback", "oddball", "mci", "stroop")
SET_SIZES = (1, 3, 5, 10)
MAIN_SET = 5
TARGET_AUC = 0.80  # the row 4 target
ALPHA = 0.05
N_BOOTSTRAP, N_SHUFFLES = 1000, 200
CURVE_POINTS = np.linspace(0, 1, 101)


def load_tables(folder):
    tables = [keep_good_people(pd.read_parquet(Path(folder) / f"{d}.parquet")) for d in DATASETS]
    return pd.concat(tables, ignore_index=True)


def split_people(trials, test_fraction=TEST_FRACTION, seed=SEED):
    """Test people: a share of each dataset and age group, with digit span's locked 9 pinned."""
    people = trials.drop_duplicates("person")[["person", "dataset", "group"]]
    test = []
    for (dataset, _), part in people.groupby(["dataset", "group"]):
        names = np.sort(part["person"].to_numpy())
        pinned = np.isin(names, [f"digit_span:{p}" for p in LOCKED_TEST_PEOPLE])
        if pinned.any():
            test.extend(names[pinned])
        else:
            test.extend(train_test_split(names, test_size=test_fraction, random_state=seed)[1])
    return np.sort(test)


def checksum(people):
    return hashlib.sha256("\n".join(np.sort(people)).encode()).hexdigest()


def trial_weights(trials, y):
    """Equal weight for datasets, for people in a dataset, and for trial kinds in a person."""
    kind = pd.Series(1.0, index=trials.index).groupby([trials["person"], y]).transform("sum")
    n_people = trials.groupby("dataset")["person"].transform("nunique")
    weight = 1.0 / (kind * n_people)
    return (weight * len(weight) / weight.sum()).to_numpy()


def fit(X, y, weights):
    return LogisticRegression(max_iter=1000).fit(X, y, sample_weight=weights)


def person_folds(trials, n_folds=N_FOLDS, seed=SEED):
    """Fold number of each trial. Folds are drawn over people, with each dataset spread evenly."""
    people = trials.drop_duplicates("person")
    names, strata = people["person"].to_numpy(), people["dataset"].to_numpy()
    fold = {}
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for number, (_, held_out) in enumerate(splitter.split(names, strata)):
        fold.update(dict.fromkeys(names[held_out], number))
    return trials["person"].map(fold).to_numpy()


def out_of_fold(X, y, weights, folds):
    scores = np.full(len(y), np.nan)
    for number in np.unique(folds):
        held_out = folds == number
        model = fit(X[~held_out], y[~held_out], weights[~held_out])
        scores[held_out] = model.decision_function(X[held_out])
    return scores


def sets_of(trials, y, scores, k, seed=SEED):
    """Average score of k trials of one person and kind. k = 1 is every trial."""
    if k == 1:
        return pd.DataFrame({"dataset": trials["dataset"].to_numpy(),
                             "person": trials["person"].to_numpy(), "y": y, "score": scores})
    y, scores, person = trial_blocks(y, scores, trials["person"].to_numpy(), k, seed)
    dataset = [p.split(":", 1)[0] for p in person]
    return pd.DataFrame({"dataset": dataset, "person": person, "y": y, "score": scores})


def dataset_aucs(sets):
    return {
        name: float(roc_auc_score(part["y"], part["score"]))
        for name, part in sets.groupby("dataset")
        if part["y"].nunique() == 2
    }


def bootstrap(sets, n=N_BOOTSTRAP, seed=SEED):
    """95% intervals of each dataset's AUC and of their mean, resampling people within a dataset."""
    rng = np.random.default_rng(seed)
    draws = {}
    for name, part in sets.groupby("dataset"):
        y, scores = part["y"].to_numpy(), part["score"].to_numpy()
        rows = list(part.groupby("person").indices.values())
        values = []
        for _ in range(n):
            pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
            one = 0 < y[pick].sum() < len(pick)
            values.append(roc_auc_score(y[pick], scores[pick]) if one else np.nan)
        draws[name] = np.array(values)
    draws["mean"] = np.mean(list(draws.values()), axis=0)
    return {k: [float(q) for q in np.nanpercentile(v, [2.5, 97.5])] for k, v in draws.items()}


def curve(y, scores, weights=None):
    fpr, tpr, _ = roc_curve(y, scores, sample_weight=weights)
    return np.interp(CURVE_POINTS, fpr, tpr).round(4).tolist()


def score_sets(sets, n_bootstrap=N_BOOTSTRAP):
    aucs = dataset_aucs(sets)
    # A dataset whose people have too few trials for this set size is left out of it.
    sets = sets[sets["dataset"].isin(aucs)]
    ci = bootstrap(sets, n_bootstrap) if n_bootstrap else {}
    # Overall curve: datasets, and the two kinds within a dataset, count equally.
    weights = 1.0 / sets.groupby(["dataset", "y"])["score"].transform("size").to_numpy()
    y, scores = sets["y"].to_numpy(), sets["score"].to_numpy()
    return {
        "mean_auc": float(np.mean(list(aucs.values()))),
        "mean_auc_ci95": ci.get("mean"),
        "overall_curve_auc": float(roc_auc_score(y, scores, sample_weight=weights)),
        "overall_curve_tpr": curve(y, scores, weights),
        "datasets": {
            name: {
                "auc": aucs[name],
                "auc_ci95": ci.get(name),
                "n_people": int(part["person"].nunique()),
                "n_scored": int(len(part)),
                "curve_tpr": curve(part["y"], part["score"]),
            }
            for name, part in sets.groupby("dataset")
        },
    }


def shuffled_means(trials, X, y, weights, folds, seed):
    """Mean AUC for each set size with labels shuffled within each person."""
    # Each person keeps their number of trials of each kind, so weights only move with the labels.
    shuffled = shuffle_within_people(y, trials["person"].to_numpy(), np.random.default_rng(seed))
    weights = trial_weights(trials, shuffled)
    scores = out_of_fold(X, shuffled, weights, folds)
    return [
        float(np.mean(list(dataset_aucs(sets_of(trials, shuffled, scores, k)).values())))
        for k in SET_SIZES
    ]


def cross_validate(trials, n_bootstrap=N_BOOTSTRAP, n_shuffles=N_SHUFFLES, jobs=1):
    trials = trials.reset_index(drop=True)
    X, y = standardise_within_person(trials).to_numpy(), trials["y"].to_numpy()
    weights, folds = trial_weights(trials, y), person_folds(trials)
    scores = out_of_fold(X, y, weights, folds)
    results = {
        str(k): score_sets(sets_of(trials, y, scores, k), n_bootstrap) for k in SET_SIZES
    }
    if n_shuffles:
        null = np.array(
            Parallel(n_jobs=jobs)(
                delayed(shuffled_means)(trials, X, y, weights, folds, 1000 + i)
                for i in range(n_shuffles)
            )
        )
        for column, k in enumerate(SET_SIZES):
            observed, chance = results[str(k)]["mean_auc"], null[:, column]
            results[str(k)]["chance"] = {
                "mean": float(chance.mean()),
                "range_95": [float(q) for q in np.percentile(chance, [2.5, 97.5])],
                "p": float((np.sum(chance >= observed) + 1) / (n_shuffles + 1)),
            }
    own, others = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for name in trials["dataset"].unique():
        here = (trials["dataset"] == name).to_numpy()
        own[here] = out_of_fold(X[here], y[here], weights[here], folds[here])
        others[here] = fit(X[~here], y[~here], weights[~here]).decision_function(X[here])
    secondary = {
        label: {str(k): dataset_aucs(sets_of(trials, y, s, k)) for k in (1, MAIN_SET)}
        for label, s in (("trained_on_own_dataset", own), ("trained_on_other_four", others))
    }
    coefficients = dict(zip(FEATURES, fit(X, y, weights).coef_[0].round(4).tolist()))
    return {"by_set_size": results, "secondary_auc": secondary, "coefficients": coefficients}


def score_locked_test(train, test, n_bootstrap=N_BOOTSTRAP):
    y = train["y"].to_numpy()
    model = fit(standardise_within_person(train).to_numpy(), y, trial_weights(train, y))
    scores = model.decision_function(standardise_within_person(test).to_numpy())
    return {
        str(k): score_sets(sets_of(test, test["y"].to_numpy(), scores, k), n_bootstrap)
        for k in SET_SIZES
    }


def counts(trials, test_people):
    people = trials.drop_duplicates("person")
    in_test = people["person"].isin(test_people)
    return {
        name: {
            "train_people": int((here & ~in_test).sum()),
            "test_people": int((here & in_test).sum()),
            "trials": int((trials["dataset"] == name).sum()),
            "share_harder": round(float(trials.loc[trials["dataset"] == name, "y"].mean()), 3),
        }
        for name in people["dataset"].unique()
        for here in [people["dataset"] == name]
    }


def run(trials, run_test=False, jobs=1):
    test_people = split_people(trials)
    in_test = trials["person"].isin(test_people)
    train = trials[~in_test].reset_index(drop=True)
    result = {
        "plan": "docs/analysis_plan_combined.md",
        "question": "Can one model tell harder from easier trials in people it has never seen?",
        "n_people": {
            "train": int(train["person"].nunique()),
            "test": int(len(test_people)),
        },
        "datasets": counts(trials, test_people),
        "test_people_sha256": checksum(test_people),
        "features": list(FEATURES),
        "cross_validation": cross_validate(train, jobs=jobs),
    }
    sizes = result["cross_validation"]["by_set_size"]
    result["works_on_real_data"] = bool(sizes["1"]["chance"]["p"] < ALPHA)
    result["good_enough_on_its_own"] = bool(sizes[str(MAIN_SET)]["mean_auc"] >= TARGET_AUC)
    result["test"] = (
        score_locked_test(train, trials[in_test].reset_index(drop=True)) if run_test else "locked"
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad combined-score")
    parser.add_argument("--input", type=Path, required=True, help="folder with the trial tables")
    parser.add_argument("--output", type=Path, default=COMBINED_RESULTS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--counts", action="store_true", help="only count people; score nothing")
    parser.add_argument("--run-test", action="store_true", help="score the locked people (once)")
    args = parser.parse_args(argv)
    trials = load_tables(args.input)
    if args.counts:
        print(json.dumps(counts(trials, split_people(trials)), indent=2))
        return
    result = run(trials, args.run_test, args.jobs)
    args.output.mkdir(parents=True, exist_ok=True)
    name = "with_test.json" if args.run_test else "summary.json"
    (args.output / name).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for k, r in result["cross_validation"]["by_set_size"].items():
        each = {d: round(v["auc"], 3) for d, v in r["datasets"].items()}
        print(k, round(r["mean_auc"], 3), r["mean_auc_ci95"], r["chance"], each)


if __name__ == "__main__":
    main()
