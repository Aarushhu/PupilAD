"""One-page map from the task battery to the project's goal, and the same for each task.

The new numbers are read from results/directed_index; the others are copied from the README named
beside them. Status is written in words as well as colour. A screening signal, not a diagnosis.
"""

import argparse
import json
from pathlib import Path

from pupilad.paths import RESULTS_DIR

TEXT, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
STATUS = {
    "real": ("SHOWN ON REAL DATA", "#257de0"),
    "part": ("PARTLY SHOWN", "#f47230"),
    "published": ("PUBLISHED + SIMULATED", "#104281"),
    "none": ("NOT TESTED YET", "#666666"),
}

PROFILES = ("amnestic_mci", "multi_domain_mci")


def read(name, folder):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def stages(folder):
    tau, chain = read("tau", folder), read("chain", folder)["results"]["published"]
    mci, steady = read("mci", folder)["profiles"], read("reliability", folder)["measures"]
    cell = next(
        c for c in tau["cells"] if c["strength"] == "published" and c["n_people"] == 200
    )
    found = cell["share_found"]
    aucs = [mci[p]["directed_auc"]["median"] for p in PROFILES]
    same = [mci[p]["same_draws_no_change_directed_auc"]["median"] for p in PROFILES]
    index = steady["lcei_directed"]
    return [
        ("1  Task battery", "makes the brain work harder,\nstep by step", "real",
         ["Known pupil effects came back", "in 3 of 3 public datasets", "",
          "78.8% of trials kept", "(target 85%)"], "Row 1 met\nRow 2 short"),
        ("2  Pupil response", "how much the pupil widens,\nin mm", "real",
         ["Memorizing vs listening:", "AUC 0.83 (target 0.80)", "",
          "Beats peak size alone, +0.12", "Same at 30 Hz (webcam speed)"],
         "Rows 4, 7, 8, 9 met"),
        ("3  LC Effort Index", "4 pupil features in one score;\nnow with a direction", "part",
         ["Positive = pupil rises less", "as the task gets harder", "",
          f"Steadiness {index['odd_even']:.2f} / {index['random_median']:.2f}", "(target 0.70)"],
         "Row 5 met (at d = 3)\nRow 3 short"),
        ("4  LC and tau link", "does the score move\nwith tau?", "published",
         ["Published: more tau, smaller", "pupil rise, r = \u22120.36 (35 people)", "",
          "Simulated, 200 people: link", f"found in {found['directed']:.0%} of studies",
          f"(old index {found['old_index']:.0%})", "",
          "Our real LC activity data:", "no clear link (44 people)"], "No row of its own"),
        ("5  Flag for follow-up", "possible MCI or\nAlzheimer's", "part",
         ["Real mild AD (48 people):", "pupil rise, AUC 0.82", "",
          f"Simulated MCI: {aucs[0]:.2f}, {aucs[1]:.2f}",
          f"(no change {same[0]:.2f}, {same[1]:.2f})", "Target 0.85", "",
          "Simulated, tau alone: MCI "
          f"{chain['directed_auc_mci']['median']:.2f},",
          f"dementia {chain['directed_auc_dementia']['median']:.2f}"], "Row 6 short"),
    ]


TASKS = [
    # Task, measured, detected, result, leads to, rows
    ("Digit span", "Pupil size while\nholding 5, 9, 13 digits", "Effort, and how it\nrises with load",
     "AUC 0.83; mild AD 0.82\n(forward/backward span)", "All 4 features of the\nLC Effort Index",
     "1, 3\u20139", "real"),
    ("N-back", "Pupil size, easier vs\nharder level", "Harder trials",
     "AUC 0.60 [0.57, 0.64]\n(shared model)", "Effort signal is real\nbut weak", "4 (extra)", "part"),
    ("Stroop", "Pupil size, clashing vs\nneutral items", "Effort of ignoring\nthe word",
     "9 of 9 effects came back;\nshared model 0.57, not clear", "Task works for groups,\nnot yet per trial",
     "1", "part"),
    ("Semantic fluency", "Recorded in the app,\nnot scored yet", "\u2013", "No public pupil data\nscored",
     "Needs data", "\u2013", "none"),
    ("Oddball (public\ndata, not in battery)", "Pupil jump to a\nrare item", "LC-type response to\nsurprise",
     "3 of 3 effects; real MCI:\n54 of 67 people respond", "Simulated AD 0.67\u20130.70",
     "1, 6", "real"),
]


def draw(path, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    figure, axis = plt.subplots(figsize=(17, 13.2))
    axis.set(xlim=(-1, 171), ylim=(0, 132))
    axis.axis("off")

    def put(x, y, text, size=11, color=TEXT, **kwargs):
        axis.text(x, y, text, fontsize=size, color=color, linespacing=1.35,
                  **{"va": "center", "ha": "center", **kwargs})

    def pill(x, y, status):
        name, colour = STATUS[status]
        put(x, y, name, 10, fontweight="bold",
            bbox=dict(fc="white", ec=colour, lw=2.2, boxstyle="round,pad=0.35"))

    put(0, 129, "PupilAD: from the task battery to the goal", 21, ha="left", fontweight="bold")
    put(0, 124.3, "Goal: use the pupil during short tasks to flag possible MCI or Alzheimer's for "
        "follow-up. A screening signal, not a diagnosis.", 13, MUTED, ha="left")
    width, gap = 30, 5
    for i, (title, small, status, lines, rows) in enumerate(stages(folder)):
        left = i * (width + gap)
        x, colour = left + width / 2, STATUS[status][1]
        axis.add_patch(FancyBboxPatch((left, 106), width, 14, fc="white", ec=colour, lw=2.6,
                                      boxstyle="round,pad=0,rounding_size=1.3"))
        put(x, 116, title, 14, fontweight="bold")
        put(x, 110.4, small, 11, MUTED)
        if i < 4:
            axis.add_patch(FancyArrowPatch((left + width + 0.4, 113), (left + width + gap - 0.4, 113),
                                           arrowstyle="-|>", mutation_scale=20, lw=2.4, color=TEXT))
        pill(x, 102, status)
        put(x, 98.5, "\n".join(lines), 10.5, va="top")
        put(x, 72.5, rows, 11, fontweight="bold")
    put(0, 67, "Task by task", 17, ha="left", fontweight="bold")
    edges = [0, 26, 53, 79, 110, 137, 150]
    names = ("Task", "What is measured", "What is detected", "Result", "What it leads to", "Rows", "Status")
    for x, name in zip(edges, names):
        put(x, 62, name, 11.5, MUTED, ha="left", fontweight="bold")
    for i, (*cells, status) in enumerate(TASKS):
        y = 55 - 9.3 * i
        axis.plot([0, 170], [y + 4.6, y + 4.6], color=GRID, lw=1)
        for x, cell in zip(edges, cells):
            put(x, y, cell, 11, ha="left", fontweight="bold" if x == 0 else "normal")
        put(150, y, STATUS[status][0].replace(" ON ", "\nON ").replace(" YET", "\nYET"), 9.5,
            ha="left", fontweight="bold",
            bbox=dict(fc="white", ec=STATUS[status][1], lw=2, boxstyle="round,pad=0.35"))
    put(0, 6.5, "AUC: 0.5 = guessing, 1.0 = perfect. Steadiness: agreement between two halves of a "
        "test (odd/even, then random halves).\nEach stage uses different people. No one has yet had "
        "both our score and a tau test, so the tau link rests on Festa et al. (2026), who used a visual search task, and on simulation."
        "\nRows 10\u201312 (which treatments may help) are a separate branch after the flag: 1 of 3 met "
        "on real ADNI data.", 10.5, MUTED, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad goal-map")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / "directed_index")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "goal_map" / "goal_map.png")
    args = parser.parse_args(argv)
    draw(args.output, args.results)
    print(args.output)


if __name__ == "__main__":
    main()
