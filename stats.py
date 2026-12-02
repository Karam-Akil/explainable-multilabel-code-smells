"""R9: paired statistical comparison.

Comparisons are paired on identical test elements. Never infer significance
from non-overlapping point estimates.
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .metrics import multilabel_metrics


def holm_bonferroni(pvalues: Sequence[float]) -> np.ndarray:
    """Return Holm-adjusted p-values, order preserved."""
    p = np.asarray(list(pvalues), dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def paired_bootstrap(
    y: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    thr_a: np.ndarray,
    thr_b: np.ndarray,
    metric: str = "f1_macro",
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Dict[str, float]:
    """Bootstrap the paired difference metric(A) - metric(B) over elements."""
    rng = np.random.default_rng(seed)
    n = len(y)
    obs = (
        multilabel_metrics(y, prob_a, thr_a)[metric]
        - multilabel_metrics(y, prob_b, thr_b)[metric]
    )
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = (
            multilabel_metrics(y[idx], prob_a[idx], thr_a)[metric]
            - multilabel_metrics(y[idx], prob_b[idx], thr_b)[metric]
        )
    alpha = (1 - level) / 2
    lo, hi = float(np.quantile(diffs, alpha)), float(np.quantile(diffs, 1 - alpha))
    # two-sided bootstrap p-value: proportion of resamples on the other side of 0
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "difference": float(obs),
        "ci_low": lo,
        "ci_high": hi,
        "p_bootstrap": float(min(p, 1.0)),
        "n_boot": int(n_boot),
    }


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Wilcoxon signed-rank on per-sample or per-label paired scores.

    The effect size is derived from the z statistic, NOT from the p-value.
    Recovering z as `norm.isf(p/2)` breaks at scale: with thousands of paired
    elements the p-value underflows to exactly 0.0, `isf(0)` is +inf, and the
    reported effect size becomes +/-Infinity -- a value that then flows into a
    results table. scipy's normal approximation returns z directly and is
    finite regardless of how small p gets.
    """
    a = np.asarray(list(a), dtype=float)
    b = np.asarray(list(b), dtype=float)
    if len(a) != len(b) or len(a) < 3:
        return {"statistic": float("nan"), "p_value": float("nan"),
                "effect_size_r": float("nan"), "n_pairs": 0,
                "p_underflow": False}
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "effect_size_r": 0.0,
                "n_pairs": 0, "p_underflow": False}

    n = int(np.sum(~np.isclose(a, b)))
    z = float("nan")
    try:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided",
                             method="approx")
        z = float(res.zstatistic)
    except (TypeError, ValueError):
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        if n > 0:
            # Normal approximation to the signed-rank statistic.
            mu = n * (n + 1) / 4.0
            sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
            z = float((float(res.statistic) - mu) / sd) if sd > 0 else float("nan")

    p = float(res.pvalue)
    return {
        "statistic": float(res.statistic),
        "p_value": p,
        # True when p is too small to represent; the comparison is significant,
        # the exact value simply is not recoverable in double precision.
        "p_underflow": bool(p == 0.0),
        "effect_size_r": float(z / np.sqrt(n)) if (n > 0 and np.isfinite(z)) else float("nan"),
        "n_pairs": n,
    }


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Non-parametric effect size, robust to the small seed counts used here."""
    a = np.asarray(list(a), dtype=float)
    b = np.asarray(list(b), dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = sum(int(x > y) for x in a for y in b)
    lt = sum(int(x < y) for x in a for y in b)
    return float((gt - lt) / (len(a) * len(b)))


def per_element_f1(y: np.ndarray, prob: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Example-based F1 per element, the paired unit for Wilcoxon."""
    yhat = (prob >= thr[None, :]).astype(np.int8)
    tp = np.sum((yhat == 1) & (y == 1), axis=1).astype(float)
    fp = np.sum((yhat == 1) & (y == 0), axis=1).astype(float)
    fn = np.sum((yhat == 0) & (y == 1), axis=1).astype(float)
    denom = 2 * tp + fp + fn
    out = np.zeros(len(y))
    nz = denom > 0
    out[nz] = 2 * tp[nz] / denom[nz]
    # elements with no true and no predicted labels count as perfect
    out[(denom == 0)] = 1.0
    return out


def compare_models(
    y: np.ndarray,
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    metric: str = "f1_macro",
    n_boot: int = 2000,
    seed: int = 0,
    correction: str = "holm",
) -> List[Dict[str, object]]:
    """All pairwise comparisons with multiplicity correction.

    predictions maps a model name to (probabilities, thresholds), all evaluated
    on the same test elements in the same order.
    """
    names = list(predictions)
    rows: List[Dict[str, object]] = []
    for a, b in itertools.combinations(names, 2):
        pa, ta = predictions[a]
        pb, tb = predictions[b]
        boot = paired_bootstrap(y, pa, pb, ta, tb, metric, n_boot, seed=seed)
        wil = wilcoxon_paired(per_element_f1(y, pa, ta), per_element_f1(y, pb, tb))
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "metric": metric,
                **boot,
                "p_wilcoxon": wil["p_value"],
                "effect_size_r": wil["effect_size_r"],
            }
        )
    if rows and correction == "holm":
        for key, out_key in (("p_bootstrap", "p_bootstrap_adj"), ("p_wilcoxon", "p_wilcoxon_adj")):
            adj = holm_bonferroni([r[key] for r in rows])
            for r, v in zip(rows, adj):
                r[out_key] = float(v)
    return rows


def compare_explainers(
    scores: Dict[str, Sequence[float]],
    higher_is_better: bool = True,
    correction: str = "holm",
) -> List[Dict[str, object]]:
    """Paired, sample-level comparison of explainer faithfulness (H3).

    `scores` maps explainer name to per-sample scores, aligned across explainers.
    """
    names = list(scores)
    rows: List[Dict[str, object]] = []
    for a, b in itertools.combinations(names, 2):
        wil = wilcoxon_paired(scores[a], scores[b])
        delta = cliffs_delta(scores[a], scores[b])
        mean_a = float(np.mean(scores[a]))
        mean_b = float(np.mean(scores[b]))
        rows.append(
            {
                "explainer_a": a,
                "explainer_b": b,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "difference": mean_a - mean_b,
                "p_wilcoxon": wil["p_value"],
                "effect_size_r": wil["effect_size_r"],
                "cliffs_delta": delta,
                "better": (a if (mean_a > mean_b) == higher_is_better else b),
            }
        )
    if rows and correction == "holm":
        adj = holm_bonferroni([r["p_wilcoxon"] for r in rows])
        for r, v in zip(rows, adj):
            r["p_wilcoxon_adj"] = float(v)
    return rows


def hypothesis_verdict(
    p_adjusted: float, difference: float, alpha: float = 0.05, direction: str = "positive"
) -> str:
    """Turn a corrected p-value into the wording used in the manuscript."""
    if np.isnan(p_adjusted):
        return "not testable"
    if p_adjusted >= alpha:
        return "not supported"
    if direction == "positive" and difference <= 0:
        return "not supported (effect in the opposite direction)"
    if direction == "negative" and difference >= 0:
        return "not supported (effect in the opposite direction)"
    return "supported"
