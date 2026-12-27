"""Row 1 figure: oddball pupil responses by tone, task and age group (mean and 95% CI).

Reads the local `person_means.csv` from `pupilad oddball-replicate` and writes a PNG of group
means only (no per-person values).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pupilad.paths import ODDBALL_DERIVED, ODDBALL_RESULTS

GROUPS = {"young": ("Young adults", "#257de0"), "older": ("Older adults", "#f47230")}
STIMULI = {
    "standard": "Standard",
    "rare_2": "Rare type 2\n(likely target)",
    "rare_3": "Rare type 3\n(likely distractor)",
}
TASKS = {"passive": "Passive (ignore the tones)", "active": "Active (respond to the target)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def summary(means):
    per_person = means.groupby(["group", "subject", "task", "stimulus"])["pdr_pct"].mean()
    rows = []
    for (group, task, stimulus), values in per_person.groupby(["group", "task", "stimulus"]):
        values = values.dropna().to_numpy()
        half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        rows.append(
            {
                "group": group,
                "task": task,
                "stimulus": stimulus,
                "mean": values.mean(),
                "low": values.mean() - half,
                "high": values.mean() + half,
                "n": len(values),
            }
        )
    return pd.DataFrame(rows)


def figure(table, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, constrained_layout=True)
    for ax, (task, title) in zip(axes, TASKS.items()):
        for offset, (group, (label, color)) in zip((-0.14, 0.14), GROUPS.items()):
            rows = table[(table["task"] == task) & (table["group"] == group)].set_index("stimulus")
            for position, stimulus in enumerate(STIMULI):
                row = rows.loc[stimulus]
                y = position + offset
                ax.plot(
                    [row["low"], row["high"]],
                    [y, y],
                    color=color,
                    linewidth=2,
                    solid_capstyle="round",
                )
                ax.plot(
                    row["mean"],
                    y,
                    "o",
                    color=color,
                    markersize=8,
                    markeredgecolor="white",
                    markeredgewidth=2,
                    label=label if position == 0 else None,
                )
        ax.set_yticks(range(len(STIMULI)), list(STIMULI.values()), fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8)
    fig.supxlabel(
        "Peak dilation within 2 s of the tone, % of baseline (mean ± 95% CI across people)",
        fontsize=9,
        color=TEXT,
    )
    fig.suptitle(
        "Row 1: oddball pupil responses replicate (Kim et al., OSF xbcr5)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad oddball-figure")
    parser.add_argument("--derived-dir", type=Path, default=ODDBALL_DERIVED)
    parser.add_argument("--output-dir", type=Path, default=ODDBALL_RESULTS)
    args = parser.parse_args(argv)
    table = summary(pd.read_csv(args.derived_dir / "person_means.csv"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure(table, args.output_dir / "row1_oddball_responses.png")


if __name__ == "__main__":
    main()
