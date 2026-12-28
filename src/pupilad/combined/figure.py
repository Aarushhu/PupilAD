"""AUC curves of the combined model: overall and for each dataset, training people only."""

import argparse
import json
from pathlib import Path

from pupilad.combined.model import CURVE_POINTS, DATASETS, TARGET_AUC
from pupilad.paths import COMBINED_RESULTS

NAMES = {
    "digit_span": "Digit span",
    "nback": "N-back",
    "oddball": "Auditory oddball",
    "mci": "Visual oddball (MCI)",
    "stroop": "Stroop",
}
BLUE, LIGHT = "#257de0", "#86b6ef"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def panel(axis, title, single, sets):
    axis.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    axis.plot(CURVE_POINTS, single[0], color=LIGHT, lw=2, label="1 trial")
    axis.plot(CURVE_POINTS, sets[0], color=BLUE, lw=2, label="Average of 5 trials")
    axis.set_title(title, fontsize=11, color=TEXT, loc="left", fontweight="bold")
    axis.text(0.98, 0.05, f"5 trials: AUC {sets[1]:.2f}\n1 trial: AUC {single[1]:.2f}",
              ha="right", va="bottom", fontsize=9.5, color=TEXT, transform=axis.transAxes)
    axis.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
    axis.grid(color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in axis.spines.values():
        side.set_visible(False)


def draw(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = result["cross_validation"]["by_set_size"]
    one, five = sizes["1"], sizes["5"]
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 8.8))
    n = result["n_people"]["train"]
    panel(axes[0, 0], f"All five together ({n} people)",
          (one["overall_curve_tpr"], one["overall_curve_auc"]),
          (five["overall_curve_tpr"], five["overall_curve_auc"]))
    for axis, name in zip(axes.flat[1:], DATASETS):
        a, b = one["datasets"][name], five["datasets"][name]
        panel(axis, f"{NAMES[name]} ({a['n_people']} people)",
              (a["curve_tpr"], a["auc"]), (b["curve_tpr"], b["auc"]))
    for axis in axes[:, 0]:
        axis.set_ylabel("Harder trials found", color=MUTED, fontsize=10)
    for axis in axes[1]:
        axis.set_xlabel("Easier trials wrongly flagged", color=MUTED, fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.17))
    figure.suptitle("One model, five datasets: telling harder from easier trials by the pupil",
                    x=0.06, ha="left", fontsize=14, fontweight="bold", color=TEXT)
    low, high = five["mean_auc_ci95"]
    verdict = "reaches" if five["mean_auc"] >= TARGET_AUC else "is under"
    figure.text(
        0.06, 0.015,
        f"Mean of the five AUCs for 5 trials: {five['mean_auc']:.2f} [{low:.2f}, {high:.2f}], which "
        f"{verdict} the {TARGET_AUC:.2f} goal. Five-fold cross-validation on training people; each\n"
        "person is scored by a model that never saw them. Test people are still locked. Stroop can "
        "include order and brightness effects.\nNot an Alzheimer's test.",
        fontsize=9, color=MUTED, ha="left", va="bottom",
    )
    figure.tight_layout(rect=(0.03, 0.09, 1, 0.97), h_pad=2.5)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad combined-figure")
    parser.add_argument("--results", type=Path, default=COMBINED_RESULTS)
    args = parser.parse_args(argv)
    result = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    draw(result, args.results / "auc_curves.png")
    print(f"wrote {args.results / 'auc_curves.png'}")


if __name__ == "__main__":
    main()
