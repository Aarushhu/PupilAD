"""Rubric row 8: is the model deciding on effort, or on something irrelevant?

Target (ELN rubric row 8): effort features rank in the model's top 3 by mean |SHAP|.

Which features count as effort was fixed before running this. Effort features describe the
task-evoked response: peak dilation, latency to peak, recovery slope, cv, area under the
curve, drift, rise time and trough. Three features are not effort:
- baseline_mm, measured before the digits (anticipation, and between-person size);
- valid_ratio, which describes data quality;
- asymmetry, the left-right eye difference.

Models: the row 4 memorize-vs-listen models on ds003838, given all 11 trial features so the
three non-effort features have a chance to rank high:
- logistic regression (`pupilad.evaluation.logistic_model`). SHAP for a linear model on
  standardized inputs is exact: coefficient x (z - mean z of the training fold), in log-odds.
- gradient boosting (`pupilad.model.nonlinear.gradient_boosting`), with shap.TreeExplainer.
The main row 4 model (9 evoked features, which already leave out baseline and valid_ratio) is
also reported.

SHAP values are computed out of fold: each development trial is explained by the model of the
fold that didn't train on that person. The locked test people are not used.

Source: Lundberg & Lee (2017), "A unified approach to interpreting model predictions",
NeurIPS 30; Lundberg et al. (2020), Nature Machine Intelligence 2:56-67 (TreeExplainer).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from pupilad.ds003838.load_decoding import FEATURE_SETS, MAIN, load_trials
from pupilad.ds003838.split import pinned_split
from pupilad.evaluation import N_FOLDS, SEED, logistic_model
from pupilad.model.nonlinear import gradient_boosting
from pupilad.paths import RESULTS_DIR

NOT_EFFORT = ("baseline_mm", "valid_ratio", "asymmetry")
TOP_K = 3  # ELN rubric row 8
SHAP_RESULTS = RESULTS_DIR / "shap"


def linear_shap(fitted, X_train, X_explain):
    """Exact SHAP (log-odds) for impute -> standardize -> logistic regression."""
    imputer, scaler, logistic = (fitted.named_steps[k] for k in fitted.named_steps)
    z_train = scaler.transform(imputer.transform(X_train))
    z_explain = scaler.transform(imputer.transform(X_explain))
    return logistic.coef_[0] * (z_explain - z_train.mean(axis=0))


def tree_shap(fitted, X_train, X_explain):
    import shap

    values = shap.TreeExplainer(fitted).shap_values(X_explain)
    values = values[1] if isinstance(values, list) else values
    return values[..., 1] if np.ndim(values) == 3 else values


MODELS = {
    "logistic": (logistic_model, linear_shap),
    "gradient_boosting": (gradient_boosting, tree_shap),
}


def out_of_fold_shap(model, explain, X, y, groups, seed=SEED):
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    values = np.full(X.shape, np.nan)
    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for train, validation in folds.split(X, y, groups):
        fitted = clone(model).fit(X[train], y[train])
        values[validation] = explain(fitted, X[train], X[validation])
    return values


def ranking(values, columns):
    importance = np.nanmean(np.abs(values), axis=0)
    order = np.argsort(importance)[::-1]
    return [{"feature": columns[i], "mean_abs_shap": float(importance[i])} for i in order]


def direction(values, X, columns):
    """Spearman correlation of each feature with its own SHAP value (sign of its effect)."""
    out = {}
    for j, column in enumerate(columns):
        frame = pd.DataFrame({"x": X[:, j], "s": values[:, j]}).dropna()
        out[column] = float(frame["x"].corr(frame["s"], method="spearman"))
    return out


def explain_model(name, columns, dev):
    make, explain = MODELS[name]
    X = dev[columns].to_numpy(float)
    values = out_of_fold_shap(make(), explain, X, dev["y"].to_numpy(), dev["subject"].to_numpy())
    ranked = ranking(values, columns)
    top = [entry["feature"] for entry in ranked[:TOP_K]]
    return {
        "features": columns,
        "ranking": ranked,
        "top": top,
        "top_all_effort": all(feature not in NOT_EFFORT for feature in top),
        "direction_spearman": direction(values, X, columns),
    }, values


def run(trials):
    people = np.unique(trials["subject"])
    development, test = pinned_split(people)
    dev = trials[trials["subject"].isin(development)].reset_index(drop=True)
    results, saved = {}, {}
    for name in MODELS:
        for set_name in ("all_trial_features", MAIN):
            key = f"{name}_{set_name}"
            results[key], saved[key] = explain_model(name, FEATURE_SETS[set_name], dev)
    main = results["logistic_all_trial_features"]
    return (
        {
            "row": 8,
            "question": "Do effort features rank in the model's top 3 by mean |SHAP|?",
            "not_effort": list(NOT_EFFORT),
            "n_trials_explained": int(len(dev)),
            "n_people": int(dev["subject"].nunique()),
            "test_people_used": False,
            "main_model": "logistic_all_trial_features",
            "met": bool(
                main["top_all_effort"]
                and results["gradient_boosting_all_trial_features"]["top_all_effort"]
            ),
            "models": results,
        },
        saved,
        dev,
    )


def figure(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["logistic_all_trial_features", "gradient_boosting_all_trial_features"]
    titles = ["Logistic regression", "Gradient boosting"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, key, title in zip(axes, keys, titles):
        ranked = result["models"][key]["ranking"][::-1]
        names = [entry["feature"] for entry in ranked]
        values = [entry["mean_abs_shap"] for entry in ranked]
        colors = ["#9aa0a6" if name in NOT_EFFORT else "#2a6fdb" for name in names]
        ax.barh(names, values, color=colors)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("mean |SHAP| (log-odds of memorize)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Row 8: which trial features drive memorize vs listen (blue = effort, grey = not effort)",
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad shap")
    parser.add_argument("--trials", type=Path, help="pupil_features_by_trial.csv")
    parser.add_argument("--output-dir", type=Path, default=SHAP_RESULTS)
    args = parser.parse_args(argv)
    result, _, _ = run(load_trials(args.trials))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "row8_shap.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    figure(result, args.output_dir / "row8_shap.png")
    for key, model in result["models"].items():
        print(key, model["top"], model["top_all_effort"])
    print("met:", result["met"])


if __name__ == "__main__":
    main()
