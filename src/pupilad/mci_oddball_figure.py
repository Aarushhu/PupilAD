"""Figure for the MCI oddball check, drawn from the committed `summary.json` (group means only)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pupilad.paths import MCI_ODDBALL_RESULTS

LINES = {"target": ("Rare targets", "#257de0"), "distractor": ("Common distractors", "#f47230")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def figure(result):
    course, test = result["mean_course_mm"], result["primary"]["target_minus_distractor"]
    time = np.array(course["time_s"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, (label, color) in LINES.items():
        mean, sem = np.array(course[key]["mean"]), np.array(course[key]["sem"])
        ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.18, lw=0)
        ax.plot(time, mean, color=color, lw=2)
        ax.annotate(label, (time[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=10)
        ax.plot(time[-1], mean[-1], "o", ms=8, color=color, mec="white", clip_on=False)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(0, 2)
    ax.set_xlabel("Seconds after the stimulus appears", color=MUTED)
    ax.set_ylabel("Pupil change from baseline, mm", color=MUTED)
    ax.set_title("Rare targets widen the pupil more in people with MCI", loc="left", fontsize=12.5, color=TEXT)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    fig.text(0.01, 0.01, f"{test['n_people']} of {result['n_people']} people with MCI passed quality control. Bands: ±1 SEM across people. "
             "No healthy group, so this\ndoesn't compare MCI with healthy. Data: Martínez-Flores (2026), CC BY 4.0.",
             fontsize=8.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def main(argv=None):
    result = json.loads((MCI_ODDBALL_RESULTS / "summary.json").read_text(encoding="utf-8"))
    figure(result).savefig(MCI_ODDBALL_RESULTS / "responses.png", dpi=170, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    main()
