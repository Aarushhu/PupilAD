"""Row 1 figure: the Stroop pupil effect per task, our pipeline beside the authors' own table.

Reads `row1_stroop_replication.json` (from `pupilad stroop-replicate`) and writes a PNG.
"""

import argparse
import json
from pathlib import Path

from pupilad.paths import STROOP_RESULTS

SERIES = {
    "our_pipeline": ("Our pipeline", "#257de0"),
    "authors_table": ("Authors' table", "#f47230"),
}
TASK_NAMES = {
    "SNI": "Single item",
    "DTB": "Dense multi-item",
    "STB": "Sparse top-to-bottom",
    "SLR": "Sparse left-to-right",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def figure(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(TASK_NAMES)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    ax.axvline(0, color=MUTED, linewidth=1)
    for offset, (key, (label, color)) in zip((-0.14, 0.14), SERIES.items()):
        for row, task in enumerate(tasks):
            effect = result[key]["stroop_effect"][task]
            if "mean_mm" not in effect:
                ax.text(
                    0.002, row + offset, "raw file missing", va="center", color=MUTED, fontsize=8
                )
                continue
            low, high = effect["ci95_mm"]
            y = row + offset
            ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(
                effect["mean_mm"],
                y,
                "o",
                color=color,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
                label=label if row == 0 else None,
            )
            if key == "our_pipeline":
                ax.text(
                    high + 0.004, y, f"p = {effect['p']:.3f}", va="center", color=TEXT, fontsize=8
                )
    labels = []
    for task in tasks:
        published = result["authors_table"]["stroop_effect"][task]["published"]["p"]
        labels.append(f"{TASK_NAMES[task]}\npublished p = {published:.3f}")
    ax.set_yticks(range(len(tasks)), labels, color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 0.105)
    ax.set_xlabel(
        "Stroop pupil effect, mm: (incongruent − scan) − (neutral − scan), mean ± 95% CI",
        color=TEXT,
        fontsize=9,
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "Row 1: the Stroop pupil effect replicates (Ziaka & Protopapas, OSF fxgkd)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad stroop-figure")
    parser.add_argument("--results-dir", type=Path, default=STROOP_RESULTS)
    args = parser.parse_args(argv)
    with open(args.results_dir / "row1_stroop_replication.json", encoding="utf-8") as handle:
        result = json.load(handle)
    figure(result, args.results_dir / "row1_stroop_effect.png")


if __name__ == "__main__":
    main()
