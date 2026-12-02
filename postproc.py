"""R4/R5/R6: file-level aggregation, decision thresholds, probability calibration.

All three operate on saved chunk-level probabilities, so they are cheap to
re-run and require no GPU. This is the part of the study that most strongly
affects macro-F1, and it can be redone in seconds once R3 has been trained.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import brier_score, expected_calibration_error, multilabel_metrics

EPS = 1e-6


# --------------------------------------------------------------------------
# R4: file-level aggregation (manuscript Eqs. 7-10)
# --------------------------------------------------------------------------
def aggregate_max(p: np.ndarray) -> np.ndarray:
    return p.max(axis=0)


def aggregate_mean(p: np.ndarray) -> np.ndarray:
    return p.mean(axis=0)


def aggregate_noisy_or(p: np.ndarray) -> np.ndarray:
    # 1 - prod(1 - p_k), computed in log space for numerical stability
    q = np.clip(1.0 - p, EPS, 1.0)
    return 1.0 - np.exp(np.log(q).sum(axis=0))


def aggregate_softmax(p: np.ndarray, tau: float) -> np.ndarray:
    z = p / max(tau, EPS)
    z = z - z.max(axis=0, keepdims=True)
    w = np.exp(z)
    w = w / np.clip(w.sum(axis=0, keepdims=True), EPS, None)
    return (w * p).sum(axis=0)


def apply_aggregator(p: np.ndarray, operator: str, tau: float = 0.25) -> np.ndarray:
    """p has shape (K, C) -> returns (C,)."""
    if operator == "max":
        return aggregate_max(p)
    if operator == "mean":
        return aggregate_mean(p)
    if operator == "noisy_or":
        return aggregate_noisy_or(p)
    if operator == "softmax":
        return aggregate_softmax(p, tau)
    raise ValueError(f"unknown aggregator: {operator}")


def aggregate_chunks(
    chunk_prob: np.ndarray,
    element_index: np.ndarray,
    operator: str,
    tau: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate chunk probabilities to element level.

    chunk_prob     : (n_chunks, C)
    element_index  : (n_chunks,) integer element id, values 0..n_elements-1
    returns (element_prob (n_elements, C), chunk_counts (n_elements,))
    """
    n_elements = int(element_index.max()) + 1 if len(element_index) else 0
    C = chunk_prob.shape[1]
    out = np.zeros((n_elements, C), dtype=np.float64)
    counts = np.zeros(n_elements, dtype=np.int32)
    order = np.argsort(element_index, kind="stable")
    sorted_idx = element_index[order]
    sorted_prob = chunk_prob[order]
    boundaries = np.flatnonzero(np.diff(sorted_idx)) + 1
    for block in np.split(np.arange(len(sorted_idx)), boundaries):
        if len(block) == 0:
            continue
        eid = int(sorted_idx[block[0]])
        out[eid] = apply_aggregator(sorted_prob[block], operator, tau)
        counts[eid] = len(block)
    return out, counts


def select_tau(
    chunk_prob: np.ndarray,
    element_index: np.ndarray,
    y: np.ndarray,
    tau_grid: Sequence[float],
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Pick the softmax aggregation temperature on validation macro-F1."""
    best_tau, best_score = tau_grid[0], -np.inf
    for tau in tau_grid:
        prob, _ = aggregate_chunks(chunk_prob, element_index, "softmax", tau)
        th = thresholds if thresholds is not None else np.full(prob.shape[1], 0.5)
        score = multilabel_metrics(y, prob, th)["f1_macro"]
        if score > best_score:
            best_tau, best_score = tau, score
    return best_tau, best_score


# --------------------------------------------------------------------------
# R5: per-label decision thresholds
# --------------------------------------------------------------------------
def select_thresholds(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    steps: int = 199,
    objective: str = "f1",
) -> np.ndarray:
    """Per-label threshold maximising validation F1 for that label.

    Chosen independently per label, which is the standard choice for multi-label
    problems and is what makes macro-F1 recoverable on rare labels. Thresholds
    are frozen before any test-set evaluation.
    """
    C = y_val.shape[1]
    grid = np.linspace(1.0 / (steps + 1), 1.0 - 1.0 / (steps + 1), steps)
    thresholds = np.full(C, 0.5, dtype=np.float64)
    for c in range(C):
        yc, pc = y_val[:, c], prob_val[:, c]
        # np.nansum, not .sum(): a column that is mostly NaN (undefined at this
        # element's granularity) with one real positive would otherwise sum to
        # NaN, and `NaN == 0` is False -- silently defeating this skip check
        # and letting the search run on a column whose true state it never
        # actually inspected.
        if np.nansum(yc) == 0:
            continue
        best_t, best_s = 0.5, -np.inf
        for t in grid:
            pred = (pc >= t).astype(np.int8)
            tp = float(np.sum((pred == 1) & (yc == 1)))
            fp = float(np.sum((pred == 1) & (yc == 0)))
            fn = float(np.sum((pred == 0) & (yc == 1)))
            if objective == "f1":
                denom = 2 * tp + fp + fn
                s = (2 * tp / denom) if denom > 0 else 0.0
            elif objective == "youden":
                tn = float(np.sum((pred == 0) & (yc == 0)))
                sens = tp / max(tp + fn, 1)
                spec = tn / max(tn + fp, 1)
                s = sens + spec - 1
            else:
                raise ValueError(objective)
            if s > best_s:
                best_t, best_s = float(t), s
        thresholds[c] = best_t
    return thresholds


def threshold_ablation(
    y_test: np.ndarray,
    prob_test: np.ndarray,
    tuned: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Compare the default 0.5 cut-off with validation-tuned per-label thresholds."""
    default = np.full(prob_test.shape[1], 0.5)
    return {
        "default_0.5": multilabel_metrics(y_test, prob_test, default),
        "validation_tuned": multilabel_metrics(y_test, prob_test, tuned),
    }


# --------------------------------------------------------------------------
# R6: temperature scaling (manuscript Eq. 18)
# --------------------------------------------------------------------------
def to_logit(p: np.ndarray, clip: float = EPS) -> np.ndarray:
    p = np.clip(p, clip, 1.0 - clip)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _nll(y: np.ndarray, logit: np.ndarray, T: float) -> float:
    """Mean negative log-likelihood over DEFINED cells only.

    `y * log(p) + (1-y) * log(1-p)` is NaN at every undefined cell (NaN
    propagates through arithmetic), and for DACOS that is most of the matrix,
    so an unguarded `np.mean` would return NaN for every candidate T and make
    the whole temperature search meaningless. NaN targets are replaced with a
    dummy 0 (their contribution is then excluded via the mask, so the dummy
    value never actually enters the average)."""
    if T <= 0:
        return float("inf")
    p = np.clip(sigmoid(logit / T), EPS, 1 - EPS)
    mask = ~np.isnan(y)
    if not mask.any():
        return float("inf")
    y_safe = np.where(mask, y, 0.0)
    terms = y_safe * np.log(p) + (1 - y_safe) * np.log(1 - p)
    return float(-np.sum(terms[mask]) / mask.sum())


def fit_temperature(
    y_val: np.ndarray, prob_val: np.ndarray, clip: float = EPS
) -> float:
    """Scalar temperature fitted by minimising validation NLL.

    Warns when the optimum lands on a search bound. A temperature pinned at
    20.0 does not mean "the fitted temperature is 20" -- it means the optimiser
    wanted to go further and was stopped, which is a symptom of a badly
    miscalibrated model rather than a converged fit. Reporting the clipped
    number as if it were the optimum would hide that.
    """
    logit = to_logit(prob_val, clip)
    lo, hi = 0.05, 20.0
    res = minimize_scalar(
        lambda t: _nll(y_val, logit, t), bounds=(lo, hi), method="bounded"
    )
    T = float(res.x)
    if T >= hi * 0.999 or T <= lo * 1.001:
        edge = "upper" if T >= hi * 0.999 else "lower"
        print(f"[calibration] WARNING temperature hit the {edge} search bound "
              f"({T:.3f} of [{lo}, {hi}]). The optimiser did not converge to an "
              f"interior optimum, which indicates severe miscalibration rather "
              f"than a fitted temperature. Do not report this as a converged "
              f"value; investigate the probability distribution first.")
    return T


def fit_temperature_label_wise(
    y_val: np.ndarray, prob_val: np.ndarray, clip: float = EPS
) -> np.ndarray:
    logit = to_logit(prob_val, clip)
    C = y_val.shape[1]
    out = np.ones(C)
    for c in range(C):
        if np.nansum(y_val[:, c]) == 0:  # see select_thresholds for why nansum
            continue
        res = minimize_scalar(
            lambda t, c=c: _nll(y_val[:, c : c + 1], logit[:, c : c + 1], t),
            bounds=(0.05, 20.0),
            method="bounded",
        )
        out[c] = float(res.x)
    return out


def apply_temperature(prob: np.ndarray, T, clip: float = EPS) -> np.ndarray:
    logit = to_logit(prob, clip)
    if np.isscalar(T):
        return sigmoid(logit / float(T))
    return sigmoid(logit / np.asarray(T)[None, :])


def calibration_report(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    y_test: np.ndarray,
    prob_test: np.ndarray,
    n_bins: int = 15,
    label_wise: bool = True,
    clip: float = EPS,
) -> Dict[str, object]:
    """Fit on validation only, apply once to test, report before/after."""
    T = fit_temperature(y_val, prob_val, clip)
    cal = apply_temperature(prob_test, T, clip)
    out: Dict[str, object] = {
        "temperature_scalar": T,
        "brier_before": brier_score(y_test, prob_test),
        "brier_after": brier_score(y_test, cal),
        "ece_before": expected_calibration_error(y_test, prob_test, n_bins),
        "ece_after": expected_calibration_error(y_test, cal, n_bins),
    }
    if label_wise:
        Tv = fit_temperature_label_wise(y_val, prob_val, clip)
        cal_lw = apply_temperature(prob_test, Tv, clip)
        out["temperature_label_wise"] = Tv.tolist()
        out["brier_after_label_wise"] = brier_score(y_test, cal_lw)
        out["ece_after_label_wise"] = expected_calibration_error(y_test, cal_lw, n_bins)

    # Temperature is fitted by minimising NLL, not ECE, so ECE can occasionally
    # move the wrong way -- most often when the uncalibrated model was already
    # near-calibrated and the fitted temperature sits close to 1. Surface it
    # rather than hide it: if this fires, report it in the manuscript instead of
    # claiming an improvement that did not happen.
    out["ece_improved"] = bool(out["ece_after"] <= out["ece_before"])
    out["brier_improved"] = bool(out["brier_after"] <= out["brier_before"])
    if not out["ece_improved"]:
        print(
            f"[calibration] WARNING: ECE rose {out['ece_before']:.4f} -> "
            f"{out['ece_after']:.4f} at T={T:.3f}. Temperature scaling optimises "
            "NLL, not ECE. Report this honestly; H4 is not supported on this run."
        )
    return out


def verify_ranking_preserved(
    prob: np.ndarray, calibrated: np.ndarray, tol: float = 1e-9
) -> bool:
    """Temperature scaling is a monotone map, so per-label ordering must survive.

    Checked by sorting on the uncalibrated score and requiring the calibrated
    score to be non-decreasing along that order. This handles ties correctly,
    which a naive argsort comparison does not: saturated probabilities produce
    ties whose relative order is arbitrary but harmless.
    """
    for c in range(prob.shape[1]):
        order = np.argsort(prob[:, c], kind="stable")
        seq = calibrated[order, c]
        if np.any(np.diff(seq) < -tol):
            return False
    return True
