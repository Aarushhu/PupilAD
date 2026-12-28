"""Draw simulated people and run the pre-registered regression on them.

Arrays have shape (studies, people), so 1,000 studies are analysed together.
"""

import numpy as np
from scipy import stats

from pupilad.tau_pupil.inputs import DIAGNOSES

STRENGTHS = {"none": 0.0, "weak": 0.1, "medium": 0.3, "strong": 0.5}  # Cohen (1988), r
ALPHA = 0.05


def linear(model, dx, mmse, age, span=None):
    c = model["coefficients"]
    out = c["intercept"] + c["mci"] * (dx == 1) + c["dementia"] * (dx == 2)
    out = out + c["mmse"] * mmse + c["age"] * age
    return out if span is None else out + c["span"] * span


def draw(tau, pupil, rho, n_studies, n_people, seed, gap="conservative", mmse_slope=True, span=False):
    """Simulated people. `rho` links the unexplained parts of tau and the rise; higher tau goes
    with a smaller rise. The same seed gives the same people for every `gap` and `mmse_slope`."""
    rng = np.random.default_rng(seed)
    shape = (n_studies, n_people)
    groups = [tau["groups"][d] for d in DIAGNOSES]
    dx = rng.choice(len(DIAGNOSES), size=shape, p=[g["share"] for g in groups])

    def by_group(name, part):
        return np.array([g[name][part] for g in groups])[dx]

    mmse_mean = by_group("mmse", 0)
    mmse = np.clip(np.rint(mmse_mean + by_group("mmse", 1) * rng.standard_normal(shape)), 0, 30)
    age = by_group("age", 0) + by_group("age", 1) * rng.standard_normal(shape)
    z_tau, z_own, z_span = (rng.standard_normal(shape) for _ in range(3))
    z_pupil = -rho * z_tau + np.sqrt(1 - rho**2) * z_own

    slope = pupil["mmse_slope_mm_per_point"] if mmse_slope else 0.0
    total_gap = pupil["ad_gap_mm"][gap]
    explained_var = (slope * pupil["healthy_mmse_sd"]) ** 2
    people = {"dx": dx, "mmse": mmse, "age": age}
    if span:
        subset = tau["digit_span_subset"]
        span_model, model = subset["span_on_diagnosis_mmse_age"], subset["log_ptau217_with_span"]
        own_span = span_model["residual_sd"] * z_span
        people["span"] = linear(span_model, dx, mmse, age) + own_span
        effect = pupil["rise_with_span"]["coefficients"]["span"]
        explained_var += (effect * span_model["residual_sd"]) ** 2
        rise_from_span = effect * own_span
    else:
        model, rise_from_span = tau["log_ptau217_on_diagnosis_mmse_age"], 0.0
    pupil_sd = np.sqrt(pupil["within_group_sd_mm"] ** 2 - explained_var)
    people["log_tau"] = (
        linear(model, dx, mmse, age, people.get("span")) + model["residual_sd"] * z_tau
    )
    people["rise"] = (
        pupil["healthy_mean_mm"]
        + total_gap * np.array([0.0, pupil["mci_share_of_gap"], 1.0])[dx]
        + slope * (mmse - mmse_mean)
        + rise_from_span
        + pupil_sd * z_pupil
    )
    people["planted_coefficient"] = float(-rho * pupil_sd / model["residual_sd"])
    return people


def regress(outcome, people, adjust_span=False):
    """Tau coefficient and two-sided p from outcome ~ log tau + diagnosis + MMSE + age."""
    y, dx = np.asarray(outcome, dtype=float), people["dx"]
    # Centred for numerical accuracy; this doesn't change the tau coefficient.
    columns = [people["log_tau"], np.ones(y.shape), dx == 1, dx == 2, people["mmse"], people["age"]]
    if adjust_span:
        columns.append(people["span"])
    x = np.stack([np.asarray(c, dtype=float) for c in columns], axis=-1)
    for k in (0, *range(4, x.shape[-1])):
        x[..., k] -= x[..., k].mean(axis=-1, keepdims=True)
    # pinv, so a small study with nobody in one diagnosis still works (that column is all 0).
    inverse = np.linalg.pinv(np.swapaxes(x, -1, -2) @ x, hermitian=True)
    beta = np.einsum("...ij,...kj,...k->...i", inverse, x, y, optimize=True)
    residual = y - np.einsum("...ki,...i->...k", x, beta)
    empty = (np.abs(x).sum(axis=-2) == 0).sum(axis=-1)
    freedom = y.shape[-1] - x.shape[-1] + empty
    se = np.sqrt((residual**2).sum(axis=-1) / freedom * inverse[..., 0, 0])
    return beta[..., 0], 2 * stats.t.sf(np.abs(beta[..., 0] / se), freedom)


def correlation(people):
    a = people["log_tau"] - people["log_tau"].mean(axis=-1, keepdims=True)
    b = people["rise"] - people["rise"].mean(axis=-1, keepdims=True)
    r = (a * b).sum(-1) / np.sqrt((a**2).sum(-1) * (b**2).sum(-1))
    freedom = a.shape[-1] - 2
    return r, 2 * stats.t.sf(np.abs(r) * np.sqrt(freedom / (1 - r**2)), freedom)


def found(estimate, p, rho, direction=-1):
    """Significant in the planted direction. With no planted link there is no direction, so a
    false alarm in either direction counts."""
    significant = np.asarray(p) < ALPHA
    return significant if rho == 0 else significant & (np.sign(estimate) == direction)
