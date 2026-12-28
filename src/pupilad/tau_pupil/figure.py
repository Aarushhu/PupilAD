"""Figure for the tau + pupil simulation, drawn from the committed result files."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pupilad.paths import TAU_PUPIL_RESULTS

# Assumed strength: one hue, light to dark; grey for no link.
COLORS = {"none": "#8a8a8a", "weak": "#86b6ef", "medium": "#257de0", "strong": "#104281"}
MEASURES = {
    "rise": ("Pupil rise itself", "#191919", "D"),
    "mean_effort": ("Mean effort (signed)", "#257de0", "o"),
    "low_load_effort": ("Low-load effort (signed)", "#86b6ef", "s"),
    "lcei": ("LC Effort Index (unsigned)", "#f47230", "o"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 20, 40, 60, 80, 100], ["0", "20", "40", "60", "80", "100%"])
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def power_panel(ax, power):
    for strength, color in COLORS.items():
        cells = [c for c in power["cells"] if c["strength"] == strength]
        x, y = [c["n_people"] for c in cells], [100 * c["share_found"] for c in cells]
        ax.plot(x, y, "o-", color=color, lw=2, ms=7, mec="white", clip_on=False)
    for strength, xy in {"none": (420, 10), "weak": (255, 27), "medium": (57, 45), "strong": (56, 87)}.items():
        rho = next(c["rho"] for c in power["cells"] if c["strength"] == strength)
        ax.text(*xy, f"{strength.capitalize()} ({rho:g})", color=TEXT, fontsize=9.5)
    ax.axhline(80, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.axhline(5, color=MUTED, lw=0.9, ls=(0, (1, 2)))
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"])
    ax.minorticks_off()
    ax.set_xlabel("People in the study", color=MUTED)
    ax.set_ylabel("Simulated studies that find the link", color=MUTED)
    style(ax, "How many people are needed")


def pipeline_panel(ax, pipeline):
    cells = {c["strength"]: c for c in pipeline["cells"] if c["scale"] == "rescaled"}
    offsets = np.linspace(-0.24, 0.24, len(MEASURES))
    for offset, (measure, (label, color, marker)) in zip(offsets, MEASURES.items()):
        shares = [100 * cells[s]["share_found"][measure] for s in COLORS]
        ax.plot(np.arange(4) + offset, shares, marker, color=color, ms=8, mec="white", label=label, clip_on=False)
    ax.axhline(5, color=MUTED, lw=0.9, ls=(0, (1, 2)))
    ax.set_xticks(range(4), [f"{s.capitalize()}\n({cells[s]['rho']:g})" for s in COLORS])
    ax.set_xlabel("Assumed link", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    style(ax, "Whole pipeline, 200 people, harder (rescaled) version")


def figure(power, pipeline):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    power_panel(axes[0], power)
    pipeline_panel(axes[1], pipeline)
    fig.suptitle("SIMULATED: could a study find a tau-pupil link, if one exists?", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01, "The link is assumed, not measured. Numbers in brackets are its strength (a correlation, Cohen 1988). Dashed line: 80%. Dotted line: 5%, the expected\n"
             "false alarms. Left: 1,000 studies per point. Right: 50 studies per point, so each share is only good to about ±14 points.",
             fontsize=8.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    return fig


def main(argv=None):
    power, pipeline = (
        json.loads((TAU_PUPIL_RESULTS / name).read_text(encoding="utf-8"))
        for name in ("power.json", "pipeline.json")
    )
    figure(power, pipeline).savefig(TAU_PUPIL_RESULTS / "simulated_power.png", dpi=170, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    main()
