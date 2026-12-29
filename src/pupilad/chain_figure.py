"""The project's chain from task to tau, with what each link rests on. Numbers come from results/."""

import argparse
import json
from pathlib import Path

from pupilad.paths import RESULTS_DIR

TEXT, MUTED = "#191919", "#666666"
# Status is written in words too, so the figure doesn't rely on colour.
STATUS = {
    "shown": ("SHOWN", "#257de0", "-"),
    "partly": ("PARTLY SHOWN", "#104281", "-"),
    "simulated": ("SIMULATED ONLY", "#666666", (0, (4, 3))),
    "not": ("NOT SHOWN", "#f47230", (0, (1.5, 2))),
}


def read(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def signed(value):
    return f"{value:+.2f}".replace("-", "\u2212")


def links():
    """Status and evidence lines of each link."""
    link, tau = read("pupil_link/summary.json"), read("adni_tau/stats.json")["primary"]
    main = link["span"]["main_adjusted_for_baseline"]
    other, lc = link["span_other_datasets"], link["lc_activity"]["overall"]
    positive = [r for r in (main, *other.values()) if r.get("p_holm", r["p"]) < 0.05 and r["rho"] > 0]
    ability = "shown" if len(positive) == 3 else "partly" if positive else "not"
    return {
        "task": ("shown", ["Memorizing vs listening:", "AUC 0.83 (sets of 5 trials)"]),
        "ability": (
            ability,
            ["Bigger response, better memory",
             f"in {len(positive)} of 3 datasets:",
             f"{signed(other['ds003838']['rho'])} ({other['ds003838']['n']} people), "
             f"{signed(other['el_haj']['rho'])} ({other['el_haj']['n']})",
             f"Not clear: {signed(main['rho'])} ({main['n']})"],
        ),
        "tau": (
            "shown",
            ["More tau, lower MMSE:",
             f"{signed(tau['MMSE']['rho'])} ({tau['MMSE']['n']:,} people)",
             "Mostly between diagnosis groups"],
        ),
        "lc": (
            "not" if lc["p_holm"] >= 0.05 else "shown",
            ["Pupil and LC brain activity: no clear",
             f"relation in our data, {signed(lc['rho'])} ({lc['n']} people)"],
        ),
        "direct": (
            "simulated",
            ["No open data has both in the same people.",
             "Simulation: 100 people needed if the link is medium, 800 if weak"],
        ),
    }


def draw(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    found = links()
    figure, axis = plt.subplots(figsize=(13, 6.9))
    axis.set(xlim=(0, 130), ylim=(0, 69))
    axis.axis("off")

    def box(x, y, title, note, width=17):
        axis.add_patch(FancyBboxPatch((x - width / 2, y - 4.5), width, 9, fc="white", ec=TEXT, lw=1.4,
                                      boxstyle="round,pad=0,rounding_size=1.2"))
        axis.text(x, y + 1.3, title, ha="center", va="center", fontsize=13, fontweight="bold", color=TEXT)
        axis.text(x, y - 2.2, note, ha="center", va="center", fontsize=9.5, color=MUTED)

    def arrow(start, end, status, bend=0.0):
        _, colour, dashes = STATUS[status]
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=20, lw=2.6,
                                       color=colour, linestyle=dashes, shrinkA=0, shrinkB=0,
                                       connectionstyle=f"arc3,rad={bend}"))

    def note(x, y, key, ha="center"):
        status, lines = found[key]
        name, colour, _ = STATUS[status]
        axis.text(x, y, name, ha=ha, va="top", fontsize=11, fontweight="bold", color=TEXT,
                  bbox=dict(fc="white", ec=colour, lw=1.8, boxstyle="round,pad=0.3"))
        axis.text(x, y - 3.6, "\n".join(lines), ha=ha, va="top", fontsize=10, color=TEXT,
                  linespacing=1.35)

    row, xs = 40, (10, 46, 84, 120)
    for x, title, small in zip(xs, ("Task", "Pupil", "Ability", "Tau"),
                               ("digit span", "effort response", "memory, thinking", "pTau217 in blood")):
        box(x, row, title, small)
    for a, b, key in zip(xs, xs[1:], ("task", "ability", "tau")):
        arrow((a + 9.2, row), (b - 9.2, row), found[key][0])
        note((a + b) / 2, row - 6.5, key)
    box(46, 9, "LC", "locus coeruleus")
    arrow((46, 14.2), (46, row - 5.2), found["lc"][0])
    note(58, 13.5, "lc", ha="left")
    arrow((46, row + 5.2), (120, row + 5.2), "simulated", bend=-0.13)
    note(83, 63.5, "direct")
    axis.text(0, 68, "From pupil to tau: what each link rests on", fontsize=16, fontweight="bold",
              color=TEXT, va="center")
    axis.text(0, 0.5, "Each link comes from different people, so they can't be joined into a pupil-to-tau "
              "score. Numbers with + or \u2212 are correlations.\nScreening signal, not a "
              "diagnosis.", fontsize=9.5, color=MUTED, va="center")
    figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad chain-figure")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "pupil_link" / "chain.png")
    args = parser.parse_args(argv)
    draw(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
