"""Poster figure: the rubric scorecard (rows 1-12), each row against its own target.

Reads only committed summary files in `results/`, so it has no per-person data. Each row
gets its own small scale because the rows measure different things (AUC, %, r, SMD, counts).
On every scale, right means better. The "v1" values are the first version of each method,
as written in `results/scorecard.md` and `results/redesign_log.md`.

Rows 10-12 are shown twice: on synthetic data (checks that the method works) and on real ADNI
data (what is scored). The headline count uses the real ADNI lines.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from pupilad.paths import RESULTS_DIR

TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
NOW_COLOR = "#257de0"  # categorical slot 1
V1_COLOR = "#666666"
TARGET_COLOR = "#191919"
STATUS = {  # status colours always come with a text label
    "met": ("#0aac23", "white", "✓ Met"),
    "synthetic": ("#0aac23", "white", "✓ Met*"),
    "short": ("#f18a59", "#0b0b0b", "✗ Short"),
}


def _load(results, name):
    return json.loads((results / name).read_text(encoding="utf-8"))


def scores(results=RESULTS_DIR):
    """One dict per rubric row. Values come from the committed result files."""
    qc = _load(results, "ds003838/qc_summary.json")
    lcei = _load(results, "lcei/stats.json")["split_half_reliability"]
    row4 = _load(results, "ds003838/row4_v2_multi_trial.json")["by_block_size"]
    row6 = _load(results, "oddball/row6_simulated_ad.json")["by_scale"]["1.0"]
    row7 = _load(results, "ds003838/row7_vs_peak_dilation.json")
    row8 = _load(results, "shap/row8_shap.json")["models"]
    row9 = _load(results, "sampling_rate/row9_sampling_rate.json")
    stage2 = _load(results, "stage2_synthetic/stage2_synthetic.json")["interventions"]
    adni = _load(results, "stage2_adni/stage2_adni.json")["exposures"]
    sweep = pd.read_csv(results / "synthetic_sweep/summary.csv")

    analysed = {k: v for k, v in stage2.items() if v["row11_enough_people"]}
    smallest_arm = min(min(v["n_after_overlap"].values()) for v in analysed.values())
    max_smd = max(v["row10_balance"]["max_abs_smd_after"] for v in analysed.values())
    worst_stability = min(v["row12_stability"]["median_pair_r"] for v in analysed.values())
    worst_drop = max(row9["row4_same_people_same_trials"][k]["drop"] for k in ("trials_1", "trials_5"))
    # the most cautious sample size in the sweep
    d3 = sweep[sweep["effect_d"] == 3.0]["cv_auc_median"].min()
    effort_top3 = min(
        sum(f not in _load(results, "shap/row8_shap.json")["not_effort"] for f in m["top"])
        for m in row8.values()
    )
    random_split = lcei["random_splits"]["lcei"]["median_spearman_brown"]

    adni_analysed = {k: v for k, v in adni.items() if v["row11_enough_people"]}
    adni_smd = {k: v["row10_balance"]["max_abs_smd_after"] for k, v in adni_analysed.items()}
    adni_stability = min(v["row12_stability"]["median_pair_r"] for v in adni_analysed.values())

    def smaller_arm(result):
        counts = result.get("n_after_overlap") or result.get("n") or {}
        return min(counts.values()) if counts else 0

    planned = {k: v for k, v in adni.items() if v["role"].startswith("planned")}
    best_planned = max(planned, key=lambda k: smaller_arm(planned[k]))
    adni_planned_arm = smaller_arm(planned[best_planned])

    return [
        dict(row=1, label="Known pupil effects reappear", unit="datasets",
             lo=0, hi=3, target=3, v1=1, now=3, fmt="{:.0f} of 3", note="digit span, Stroop, oddball", status="met"),
        dict(row=2, label="Trials kept after cleaning", unit="%",
             lo=50, hi=100, target=85, v1=None,
             now=100 * qc["cutoffs"]["current (half)"]["share_of_their_trials_kept"],
             fmt="{:.1f}%", status="short"),
        dict(row=3, label="Split-half reliability (LCEI)", unit="r",
             lo=0, hi=1, target=0.70, v1=None,
             now=lcei["odd_even"]["lcei"]["spearman_brown"], fmt="{:.2f}",
             note=f"{random_split:.2f} on random splits", status="short"),
        dict(row=4, label="Memorize vs listen", unit="AUC",
             lo=0.5, hi=1, target=0.80, v1=row4["1"]["auc"], now=row4["5"]["auc"],
             fmt="{:.2f}", note="sets of 5 trials", status="met"),
        dict(row=5, label="Planted effect found (synthetic)", unit="AUC",
             lo=0.5, hi=1, target=0.95, v1=0.80, now=d3,
             fmt="{:.2f}", note="at d = 3", status="met"),
        dict(row=6, label="Simulated MCI / AD detected", unit="AUC",
             lo=0.5, hi=1, target=0.85, v1=0.58, now=row6["all_6"]["median_auc"],
             fmt="{:.2f}", note="oddball AD, published d", status="short"),
        dict(row=7, label="Full features beat peak dilation", unit="AUC gain",
             lo=0, hi=0.2, target=0.05, v1=None, now=row7["difference"],
             fmt="+{:.3f}", note=f"p = {row7['p_a_not_better']:.4f}", status="met"),
        dict(row=8, label="Effort features in SHAP top 3", unit="features",
             lo=0, hi=3, target=3, v1=None, now=effort_top3,
             fmt="{:.0f} of 3", note="all 4 models", status="met"),
        dict(row=9, label="Holds at 30 Hz", unit="AUC drop",
             lo=0.10, hi=0, target=0.05, v1=None, now=max(worst_drop, 0.0),
             fmt="{:.2f}", note="lower is better", status="met"),
        dict(row=10, label="Stage 2 groups balanced", sublabel="synthetic: method check",
             unit="max SMD", lo=0.6, hi=0, target=0.10, v1=None, now=max_smd,
             fmt="{:.2f}", note="lower is better", status="synthetic", counts=False),
        dict(row=10, label="", sublabel="real ADNI (scored)", unit="max SMD",
             lo=0.6, hi=0, target=0.10, v1=None, now=max(adni_smd.values()),
             fmt="{:.2f}", note=f"statin {adni_smd.get('statin', float('nan')):.3f}",
             status="met" if max(adni_smd.values()) < 0.10 else "short"),
        dict(row=11, label="Stage 2 people per arm", sublabel="synthetic: method check",
             unit="smallest arm", lo=0, hi=400, target=50, v1=None, now=smallest_arm,
             fmt="{:.0f}", note="rare arm: published effects", status="synthetic", counts=False),
        dict(row=11, label="", sublabel="real ADNI (scored)", unit="best planned",
             lo=0, hi=400, target=50, v1=None, now=adni_planned_arm,
             fmt="{:.0f}", note="sleep; other 3: none",
             status="met" if adni_planned_arm >= 50 else "short"),
        dict(row=12, label="Stage 2 stability (10 runs)", sublabel="synthetic: method check",
             unit="r", lo=0.5, hi=1, target=0.80, v1=0.69, now=worst_stability,
             fmt="{:.2f}", note="v1: 400 trees", status="synthetic", counts=False),
        dict(row=12, label="", sublabel="real ADNI (scored)", unit="r",
             lo=0.5, hi=1, target=0.80, v1=None, now=adni_stability,
             fmt="{:.2f}", note="2 drug classes analysed",
             status="met" if adni_stability >= 0.80 else "short"),
    ]


def _position(value, row):
    return (value - row["lo"]) / (row["hi"] - row["lo"])


def figure(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 8.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.07)
    ax.set_xlim(-1.32, 1.62)
    ax.set_ylim(len(rows) - 0.4, -0.9)
    ax.axis("off")

    for y, row in enumerate(rows):
        if row["row"] % 2 == 1:  # the two lines of rows 10-12 share a band
            ax.axhspan(y - 0.5, y + 0.5, xmin=0, xmax=1, color="#f9f9f9", zorder=0)
        if row["label"]:
            ax.text(-1.30, y, f"{row['row']}", va="center", fontsize=10, color=MUTED)
        if row.get("sublabel"):
            ax.text(-1.20, y - 0.14, row["label"], va="center", fontsize=10, color=TEXT)
            ax.text(-1.20, y + (0.22 if row["label"] else 0), row["sublabel"], va="center",
                    fontsize=8 if row["label"] else 9, color=MUTED,
                    fontweight="normal" if row["label"] else "bold")
        else:
            ax.text(-1.20, y, row["label"], va="center", fontsize=10, color=TEXT)
        ax.text(-0.10, y, row["unit"], va="center", ha="right", fontsize=8, color=MUTED)

        # track with its scale ends
        ax.plot([0, 1], [y, y], color=GRID, linewidth=4, solid_capstyle="round", zorder=1)
        for end, value in ((0, row["lo"]), (1, row["hi"])):
            if abs(_position(row["target"], row) - end) < 0.02:
                continue
            ax.text(end, y + 0.34, f"{value:g}", ha="center", va="center", fontsize=6.5,
                    color=MUTED)

        target = _position(row["target"], row)
        ax.plot([target, target], [y - 0.24, y + 0.24], color=TARGET_COLOR, linewidth=2,
                solid_capstyle="butt", zorder=6)  # drawn over the dot when on target
        ax.text(target, y + 0.36, f"{row['target']:g}", ha="center", va="center",
                fontsize=6.5, color=TEXT, fontweight="bold")

        now = min(max(_position(row["now"], row), 0), 1)
        if row["v1"] is not None:
            v1 = _position(row["v1"], row)
            ax.plot([v1, now], [y, y], color=NOW_COLOR, linewidth=2, alpha=0.45, zorder=2)
            ax.plot(v1, y, "o", markersize=8, markerfacecolor="white",
                    markeredgecolor=V1_COLOR, markeredgewidth=1.6, zorder=4)
        ax.plot(now, y, "o", markersize=10, color=NOW_COLOR, markeredgecolor="white",
                markeredgewidth=2, zorder=5)

        value = row["fmt"].format(row["now"])
        ax.text(1.06, y - 0.08 if row.get("note") else y, value, va="center", fontsize=10,
                color=TEXT, fontweight="bold")
        if row.get("note"):
            ax.text(1.06, y + 0.24, row["note"], va="center", fontsize=7, color=MUTED)

        fill, ink, label = STATUS[row["status"]]
        ax.text(1.53, y, label, va="center", ha="center", fontsize=9, color=ink,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=fill, edgecolor="none"))

    # header and legend
    for x, text, ha in ((-1.30, "Row", "left"), (-1.20, "What it asks", "left"),
                        (0.5, "Result on its own scale (right = better)", "center"),
                        (1.06, "Now", "left"), (1.53, "Status", "center")):
        ax.text(x, -0.75, text, ha=ha, va="center", fontsize=8.5, color=MUTED, fontweight="bold")
    ax.plot([-1.30, 1.60], [-0.5, -0.5], color=GRID, linewidth=1)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=10, color=NOW_COLOR,
                   markeredgecolor="white", markeredgewidth=2, label="Now (with logged redesigns)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white",
                   markeredgecolor=V1_COLOR, markeredgewidth=1.6, label="v1 (where it differs)"),
        plt.Line2D([], [], marker="|", linestyle="", markersize=14, markeredgewidth=2,
                   color=TARGET_COLOR, label="Target"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.925), ncol=3,
               frameon=False, fontsize=8.5)
    scored = [r for r in rows if r.get("counts", True)]
    met = sum(r["status"] != "short" for r in scored)
    fig.suptitle(f"PupilAD rubric scorecard: {met} of {len(scored)} rows met",
                 x=0.02, y=0.975, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    fig.text(0.02, 0.03,
             "* Synthetic data: shows the method works. Rows 10–12 are scored on real ADNI data "
             "(352 people; observational, not evidence that any drug works).\n"
             "Rows 1–9: development data only; the locked test set is not yet opened. "
             "A screening signal, not a diagnosis.",
             fontsize=7.5, color=MUTED)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad scorecard-figure")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    figure(scores(args.results_dir), args.results_dir / "scorecard.png")


if __name__ == "__main__":
    main()
