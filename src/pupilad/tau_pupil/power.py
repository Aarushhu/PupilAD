"""How often the pre-registered regression finds an assumed tau-pupil link (simulated)."""

import argparse
import json
from pathlib import Path

import numpy as np

from pupilad.paths import TAU_PUPIL_RESULTS
from pupilad.tau_pupil.inputs import load_inputs
from pupilad.tau_pupil.people import STRENGTHS, correlation, draw, found, regress

SIZES = (50, 100, 200, 400, 800)
N_STUDIES = 1000
FALSE_ALARM_RANGE = (0.036, 0.064)  # 5% +/- binomial 95% range for 1,000 studies
TARGET_POWER = 0.80
MAX_BIAS = 0.20
SPAN_CHECK_N = 200
SCENARIOS = [(gap, slope) for gap in ("conservative", "large") for slope in (True, False)]


def seed_for(strength, n, stream=0):
    return [0, stream, list(STRENGTHS).index(strength), n]


def one_cell(tau, pupil, strength, n, n_studies):
    rho, plain = STRENGTHS[strength], {}
    for gap, slope in SCENARIOS:
        people = draw(tau, pupil, rho, n_studies, n, seed_for(strength, n), gap, slope)
        estimate, p = regress(people["rise"], people)
        r, p_plain = correlation(people)
        label = f"{gap} gap, MMSE slope {'from step 2' if slope else '0'}"
        plain[label] = {
            "share_found_adjusted": float(found(estimate, p, rho).mean()),
            "share_found_plain_correlation": float(found(r, p_plain, rho).mean()),
            "median_plain_r": float(np.median(r)),
        }
        if (gap, slope) == SCENARIOS[0]:
            primary = {
                "share_found": float(found(estimate, p, rho).mean()),
                "median_coefficient": float(np.median(estimate)),
                "planted_coefficient": people["planted_coefficient"],
            }
    return {"strength": strength, "rho": rho, "n_people": n, **primary, "scenarios": plain}


def smallest_n(cells, strength):
    enough = [
        c["n_people"]
        for c in cells
        if c["strength"] == strength and c["share_found"] >= TARGET_POWER
    ]
    return min(enough) if enough else None


def span_check(tau, pupil, n_studies):
    rows = []
    for strength, rho in STRENGTHS.items():
        people = draw(
            tau, pupil, rho, n_studies, SPAN_CHECK_N, seed_for(strength, SPAN_CHECK_N, 1), span=True
        )
        rows.append(
            {
                "strength": strength,
                "rho": rho,
                **{
                    name: float(found(*regress(people["rise"], people, adjust), rho).mean())
                    for name, adjust in (
                        ("share_found_adjusting_for_span", True),
                        ("share_found_ignoring_span", False),
                    )
                },
            }
        )
    return {"n_people": SPAN_CHECK_N, "n_studies": n_studies, "rows": rows}


def run(tau, pupil, sizes=SIZES, n_studies=N_STUDIES):
    cells = [one_cell(tau, pupil, s, n, n_studies) for s in STRENGTHS for n in sizes]
    null = [c for c in cells if c["rho"] == 0]
    low, high = FALSE_ALARM_RANGE
    largest = next(c for c in cells if c["strength"] == "medium" and c["n_people"] == max(sizes))
    bias = largest["median_coefficient"] / largest["planted_coefficient"] - 1
    return {
        "label": "SIMULATED people; the tau-pupil link is assumed, not measured",
        "n_studies_per_cell": n_studies,
        "false_alarms": {
            "pass_range": list(FALSE_ALARM_RANGE),
            "by_n": {str(c["n_people"]): c["share_found"] for c in null},
            "pooled": float(np.mean([c["share_found"] for c in null])),
            "outside_range": [
                c["n_people"] for c in null if not low <= round(c["share_found"], 6) <= high
            ],
            "met": all(low <= round(c["share_found"], 6) <= high for c in null),
        },
        "estimate_check": {
            "strength": "medium",
            "n_people": max(sizes),
            "relative_error": float(bias),
            "met": bool(abs(bias) <= MAX_BIAS),
        },
        "smallest_tested_n_for_80_percent_power": {
            s: smallest_n(cells, s) for s, rho in STRENGTHS.items() if rho > 0
        },
        "cells": cells,
        "digit_span_check_exploratory": span_check(tau, pupil, n_studies),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad tau-pupil-power")
    parser.add_argument("--out", type=Path, default=TAU_PUPIL_RESULTS)
    args = parser.parse_args(argv)
    result = run(*load_inputs(args.out))
    (args.out / "power.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
