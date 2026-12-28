"""Figure for the mild Alzheimer's pilot, drawn from the committed `pilot.json` (group summaries)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from pupilad.patient_pilot import MET_AUC, PARTLY_AUC
from pupilad.paths import PATIENT_AD_RESULTS

GROUPS = {"healthy": ("Healthy (n = 24)", "#257de0"), "ad": ("Mild Alzheimer's (n = 24)", "#f47230")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CONDITIONS = {"counting_mm": "Counting\n(easy)", "forward_mm": "Forward\nspan", "backward_mm": "Backward\nspan (hard)"}
ROWS = {
    "rise_backward": "Rise, counting to backward\n(primary)",
    "rise_backward_pct": "Same rise, as % of counting",
    "rise_forward": "Rise, counting to forward",
    "counting_mm": "Counting size alone\n(setting check)",
    "span_backward": "Backward span score\n(behaviour)",
}


def figure(result):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), width_ratios=[1, 1.15])
    for shift, (key, (label, color)) in zip((-0.04, 0.04), GROUPS.items()):
        n = result[f"n_{key}"]
        means, sds = np.array(
            [result["pupil_mm_by_condition"][c][f"{key}_mean_sd"] for c in CONDITIONS]
        ).T
        half = stats.t.ppf(0.975, n - 1) * sds / np.sqrt(n)
        x = np.arange(3) + shift
        left.errorbar(x, means, half, color=color, lw=2, marker="o", ms=8, mec="white", capsize=0)
        left.text(0.02, 0.96 if key == "healthy" else 0.89, f"● {label}", color=color,
                  transform=left.transAxes, fontsize=10, va="top")
    left.set_xticks(range(3), CONDITIONS.values())
    left.set_xlim(-0.3, 2.3)
    left.set_ylim(1, 4)
    left.set_ylabel("Mean pupil size, mm (95% CI)", color=MUTED)
    left.set_title("The pupil grows less with effort in mild AD", loc="left", fontsize=12, color=TEXT)
    left.grid(axis="y", color=GRID)

    for i, name in enumerate(ROWS):
        y, m = len(ROWS) - 1 - i, result["measures"][name]
        color = "#257de0" if name == "rise_backward" else MUTED
        right.plot(m["auc_ci95"], [y, y], color=color, lw=2)
        right.plot(m["auc"], y, "o", ms=9, color=color, mec="white")
        right.text(1.03, y, f"{m['auc']:.2f}", va="center", color=TEXT, fontsize=10)
    top = len(ROWS) - 0.45
    for value, label in ((0.5, "chance"), (PARTLY_AUC, "partly"), (MET_AUC, "met")):
        right.axvline(value, color=MUTED, lw=1, ls=":" if value != 0.5 else "-", zorder=0)
        right.text(value, top, label, ha="center", va="bottom", color=MUTED, fontsize=9)
    right.set_yticks(range(len(ROWS)), list(ROWS.values())[::-1])
    right.set_xlim(0.4, 1.02)
    right.set_ylim(-0.6, top)
    right.set_xlabel("AUC, AD vs healthy (95% CI)", color=MUTED)
    right.set_title("How well each measure separates the groups", loc="left", fontsize=12, color=TEXT, pad=20)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Real patients, small pilot; a screening signal, not a diagnosis. Patients were tested in a clinic and "
             "controls at a university, so the setting may\nexplain part of the gap. Data: El Haj et al. (2022).",
             fontsize=8.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def main(argv=None):
    result = json.loads((PATIENT_AD_RESULTS / "pilot.json").read_text(encoding="utf-8"))
    figure(result).savefig(PATIENT_AD_RESULTS / "pilot.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
