"""Evaluator: multi-label metrics, calibration measures, bootstrap intervals.

The micro-F1 sanity check in `assert_micro_within_per_label` is the guard that
catches the class of inconsistency where a reported micro-F1 cannot belong to
the same run as the reported per-label F1 values.

NaN convention: `y` may contain NaN, meaning a label is undefined at that
element's granularity (DACOS: a class-level element has no Long Parameter List
verdict, and vice versa). Every function here treats NaN as "exclude this cell
from this label's computation" -- never as a negative. Scoring an undefined
cell as a true negative would inflate every aggregate on the dataset, which is
the exact error the granularity mask exists to prevent. sklearn's metric
functions reject NaN outright, so labels are computed by hand from TP/FP/FN
counts restricted to that label's defined rows, then combined into
macro/micro/weighted exactly as sklearn does for the NaN-free case -- this
produces numerically identical results to the previous sklearn-based
implementation whenever y has no missing cells (SmellyCode++ always; DACOS
never), so nothing changes for a dataset that has no masking to do.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _label_counts(yc: np.ndarray, yhat_c: np.ndarray) -> Tuple[int, int, int, int, int]:
    """TP, FP, FN, TN, n_defined for one label column, NaN rows excluded."""
    defined = ~np.isnan(yc)
    yc, yhat_c = yc[defined], yhat_c[defined]
    tp = int(np.sum((yhat_c == 1) & (yc == 1)))
    fp = int(np.sum((yhat_c == 1) & (yc == 0)))
    fn = int(np.sum((yhat_c == 0) & (yc == 1)))
    tn = int(np.sum((yhat_c == 0) & (yc == 0)))
    return tp, fp, fn, tn, int(defined.sum())


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 0.0


def _precision(tp: int, fp: int) -> float:
    return (tp / (tp + fp)) if (tp + fp) > 0 else 0.0


def _recall(tp: int, fn: int) -> float:
    return (tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def _safe_auc(y: np.ndarray, p: np.ndarray, kind: str) -> float:
    """AUC is undefined for a label with a single class present, or with no
    defined rows at all (every element undefined at this granularity)."""
    out = []
    for c in range(y.shape[1]):
        yc = y[:, c]
        defined = ~np.isnan(yc)
        yc_d, pc_d = yc[defined], p[defined, c]
        if len(yc_d) == 0 or yc_d.min() == yc_d.max():
            continue
        if kind == "roc":
            out.append(roc_auc_score(yc_d, pc_d))
        else:
            out.append(average_precision_score(yc_d, pc_d))
    return float(np.mean(out)) if out else float("nan")


def binarise(prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return (prob >= thresholds[None, :]).astype(np.int8)


def multilabel_metrics(
    y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray
) -> Dict[str, float]:
    yhat = binarise(prob, thresholds)
    C = y.shape[1]

    tp_tot = fp_tot = fn_tot = 0
    per_label_f1: List[float] = []
    supports: List[int] = []
    for c in range(C):
        tp, fp, fn, _tn, _nd = _label_counts(y[:, c], yhat[:, c])
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        per_label_f1.append(_f1(tp, fp, fn))
        supports.append(tp + fn)  # positives among this label's defined rows

    f1_macro = float(np.mean(per_label_f1)) if per_label_f1 else float("nan")
    f1_micro = _f1(tp_tot, fp_tot, fn_tot)
    total_support = sum(supports)
    f1_weighted = (
        float(np.average(per_label_f1, weights=supports))
        if total_support > 0 else f1_macro
    )

    defined = ~np.isnan(y)
    n_defined_cells = int(defined.sum())
    # `yhat != y` is True for every NaN cell too (NaN compares unequal to
    # anything), so the mismatch mask must be intersected with `defined`
    # explicitly rather than relying on the comparison to exclude them.
    mismatches = (yhat != y) & defined
    hamming = float(mismatches.sum() / n_defined_cells) if n_defined_cells else float("nan")

    # Subset accuracy asks "did we get the whole label set exactly right",
    # which is only answerable for a row where every label is defined.
    full_rows = defined.all(axis=1)
    subset_accuracy = (
        float(np.mean(np.all(yhat[full_rows] == y[full_rows], axis=1)))
        if full_rows.any() else float("nan")
    )

    return {
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "hamming_loss": hamming,
        "subset_accuracy": subset_accuracy,
        "pr_auc_macro": _safe_auc(y, prob, "pr"),
        "roc_auc_macro": _safe_auc(y, prob, "roc"),
    }


def per_label_metrics(
    y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray, labels: Sequence[str]
) -> List[Dict[str, float]]:
    yhat = binarise(prob, thresholds)
    rows = []
    for c, lab in enumerate(labels):
        tp, fp, fn, _tn, nd = _label_counts(y[:, c], yhat[:, c])
        rows.append(
            {
                "label": lab,
                "precision": _precision(tp, fp) if nd else float("nan"),
                "recall": _recall(tp, fn) if nd else float("nan"),
                "f1": _f1(tp, fp, fn) if nd else float("nan"),
                "support": tp + fn,
                "threshold": float(thresholds[c]),
                "n_defined": nd,
            }
        )
    return rows


def assert_micro_within_per_label(
    metrics: Dict[str, float], per_label: List[Dict[str, float]], tol: float = 1e-6
) -> None:
    """micro-F1 pools TP/FP/FN across labels, so it is a ratio of sums and by
    the mediant inequality must lie between the smallest and largest per-label
    F1. A violation means the two tables came from different runs.

    A label with zero defined rows in this split has no F1 to compare against
    (its `f1` is NaN) and is excluded from the range, not treated as 0."""
    f1s = [r["f1"] for r in per_label if not np.isnan(r["f1"])]
    if not f1s:
        return
    lo, hi = min(f1s), max(f1s)
    micro = metrics["f1_micro"]
    if not (lo - tol <= micro <= hi + tol):
        raise AssertionError(
            f"micro-F1 {micro:.4f} lies outside the per-label F1 range "
            f"[{lo:.4f}, {hi:.4f}]. These cannot come from the same run."
        )


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
def brier_score(y: np.ndarray, prob: np.ndarray) -> float:
    """Mean over DEFINED cells. `np.nanmean` ignores NaN entries rather than
    letting a single undefined cell turn the whole-array mean into NaN."""
    diff2 = (prob - y) ** 2
    return float(np.nanmean(diff2)) if not np.all(np.isnan(diff2)) else float("nan")


def expected_calibration_error(
    y: np.ndarray, prob: np.ndarray, n_bins: int = 15
) -> float:
    """Label-wise ECE averaged over labels (manuscript Eqs. 20-21).

    Each label's bins are normalised by ITS OWN defined-row count, not by the
    full element count `n`. Otherwise a label that is undefined on most
    elements (as every DACOS label is, by construction) would have its
    confidence-accuracy gap deflated by rows that say nothing about it. For a
    label with no missing cells (always true for SmellyCode++) the defined
    count equals `n` and this is identical to the original formula."""
    _, C = y.shape
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    totals = []
    for c in range(C):
        p, t = prob[:, c], y[:, c]
        defined = ~np.isnan(t)
        p_d, t_d = p[defined], t[defined]
        nd = len(t_d)
        if nd == 0:
            continue
        idx = np.clip(np.digitize(p_d, edges[1:-1], right=False), 0, n_bins - 1)
        acc = 0.0
        for b in range(n_bins):
            m = idx == b
            cnt = int(m.sum())
            if cnt == 0:
                continue
            acc += (cnt / nd) * abs(t_d[m].mean() - p_d[m].mean())
        totals.append(acc)
    return float(np.mean(totals)) if totals else float("nan")


def reliability_curve(
    y: np.ndarray, prob: np.ndarray, n_bins: int = 15
) -> List[Dict[str, float]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    idx = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, n_bins - 1)
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        rows.append(
            {
                "bin": b,
                "bin_lo": float(edges[b]),
                "bin_hi": float(edges[b + 1]),
                "count": int(m.sum()),
                "confidence": float(prob[m].mean()),
                "accuracy": float(y[m].mean()),
            }
        )
    return rows


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
def bootstrap_ci(
    y: np.ndarray,
    prob: np.ndarray,
    thresholds: np.ndarray,
    metric: str = "f1_macro",
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Percentile bootstrap over test elements. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    point = multilabel_metrics(y, prob, thresholds)[metric]
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            draws[b] = multilabel_metrics(y[idx], prob[idx], thresholds)[metric]
        except Exception:
            draws[b] = np.nan
    draws = draws[~np.isnan(draws)]
    alpha = (1.0 - level) / 2.0
    return point, float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))


def seed_summary(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def fmt_mean_sd(values: Sequence[float], digits: int = 3) -> str:
    s = seed_summary(values)
    return f"{s['mean']:.{digits}f} $\\pm$ {s['sd']:.{digits}f}"
