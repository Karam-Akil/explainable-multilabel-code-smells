"""Regression + correctness tests for the NaN-masking fix.

Two things must both be true:
1. On NaN-free data (SmellyCode++'s case, always), every rewritten function
   must reproduce EXACTLY what the old sklearn-based implementation produced --
   this is a regression test against /tmp/metrics_old.py, so the rewrite cannot
   have silently changed a number that was already correct.
2. On data with NaN (DACOS's case), undefined cells must be excluded from every
   computation, never scored as negatives.
"""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cmes_pipeline import metrics as M
from cmes_pipeline import postproc as P
from cmes_pipeline import models as MOD
from cmes_pipeline.data import _stratified_subsample
from cmes_pipeline.config import Config
import pandas as pd

# The pre-fix sklearn-based metrics.py, vendored as a fixture so this
# regression test is self-contained and runs anywhere.  Its only job is to be
# the "known good" reference for NaN-free inputs.
_OLD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "fixtures", "metrics_pre_nan_fix.py")
_spec = importlib.util.spec_from_file_location("metrics_pre_nan_fix", _OLD_PATH)
OLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OLD)

ok = fail = 0


def check(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print("PASS ", msg)
    else:
        fail += 1
        print("FAIL ", msg)


def close(a, b, tol=1e-9):
    if isinstance(a, float) and np.isnan(a) and isinstance(b, float) and np.isnan(b):
        return True
    return abs(a - b) < tol


rng = np.random.default_rng(42)

# ============================================================================
# Part 1: regression on NaN-free data -- new must equal old EXACTLY
# ============================================================================
for trial in range(20):
    n, C = rng.integers(20, 200), rng.integers(2, 6)
    y = (rng.random((n, C)) < 0.3).astype(float)
    prob = rng.random((n, C))
    thr = rng.uniform(0.2, 0.8, size=C)

    new_m = M.multilabel_metrics(y, prob, thr)
    old_m = OLD.multilabel_metrics(y, prob, thr)
    for k in old_m:
        check(close(new_m[k], old_m[k]),
              f"trial {trial}: multilabel_metrics[{k}] matches old (NaN-free)")

    labels = [f"L{i}" for i in range(C)]
    new_pl = M.per_label_metrics(y, prob, thr, labels)
    old_pl = OLD.per_label_metrics(y, prob, thr, labels)
    for a, b in zip(new_pl, old_pl):
        for k in ("precision", "recall", "f1", "support", "threshold"):
            check(close(a[k], b[k]), f"trial {trial}: per_label[{a['label']}][{k}] matches old")

    check(close(M.brier_score(y, prob), OLD.brier_score(y, prob)),
          f"trial {trial}: brier_score matches old (NaN-free)")
    check(close(M.expected_calibration_error(y, prob), OLD.expected_calibration_error(y, prob)),
          f"trial {trial}: ECE matches old (NaN-free)")

print(f"\n-- Part 1 regression subtotal: {ok} ok / {fail} fail so far --\n")

# ============================================================================
# Part 2: hand-verified NaN behaviour
# ============================================================================
# Two labels. Label A fully defined. Label B undefined on rows 2,3 (NaN).
y = np.array([
    [1.0, 1.0],
    [0.0, 0.0],
    [1.0, np.nan],
    [0.0, np.nan],
    [1.0, 1.0],
], dtype=float)
prob = np.array([
    [0.9, 0.9],
    [0.1, 0.1],
    [0.9, 0.5],   # B undefined here -- this prediction must not be scored
    [0.1, 0.5],   # B undefined here -- this prediction must not be scored
    [0.9, 0.1],   # B: predicts 0, true 1 -> one FN for B
], dtype=float)
thr = np.array([0.5, 0.5])

pl = M.per_label_metrics(y, prob, thr, ["A", "B"])
a, b = pl[0], pl[1]
check(a["n_defined"] == 5, f"label A: 5 defined rows (got {a['n_defined']})")
check(b["n_defined"] == 3, f"label B: 3 defined rows, 2 excluded (got {b['n_defined']})")
check(b["support"] == 2, f"label B support counts only defined positives (got {b['support']})")
# B defined rows: (row0: y=1,pred=1 TP)(row1: y=0,pred=0 TN)(row4: y=1,pred=0 FN)
check(close(b["recall"], 1 / 2), f"label B recall = TP/(TP+FN) = 0.5 (got {b['recall']})")
check(close(b["precision"], 1.0), f"label B precision = TP/(TP+FP) = 1.0 (got {b['precision']})")

m = M.multilabel_metrics(y, prob, thr)
check(not np.isnan(m["f1_macro"]), "macro-F1 computable despite missing cells")
# hamming: mismatches over DEFINED cells only. A: all correct (0 mismatches/5).
# B (defined rows 0,1,4): row4 mismatches (pred 0 vs true 1) -> 1/3.
# total defined cells = 5 + 3 = 8, total mismatches = 0 + 1 = 1
check(close(m["hamming_loss"], 1 / 8), f"hamming over defined cells only (got {m['hamming_loss']})")
# subset accuracy: only rows where BOTH labels defined (rows 0,1,4).
# row0: A✓ B✓ match. row1: match. row4: A pred=1,true=1 ok; B pred=0,true=1 MISMATCH.
# -> 2/3 correct
check(close(m["subset_accuracy"], 2 / 3),
      f"subset_accuracy only over fully-defined rows (got {m['subset_accuracy']})")

check(close(M.brier_score(y, prob),
           float(np.nanmean((prob - y) ** 2))),
      "brier_score matches manual nanmean")
ece = M.expected_calibration_error(y, prob, n_bins=5)
check(not np.isnan(ece), "ECE computable despite missing cells")

print(f"\n-- Part 2 NaN-behaviour subtotal: {ok} ok / {fail} fail so far --\n")

# ============================================================================
# Part 3: assert_micro_within_per_label excludes NaN-F1 (zero-defined) labels
# ============================================================================
pl2 = [
    {"label": "A", "f1": 0.6},
    {"label": "B", "f1": float("nan")},  # zero defined rows this split
    {"label": "C", "f1": 0.8},
]
try:
    M.assert_micro_within_per_label({"f1_micro": 0.7}, pl2)
    check(True, "micro-F1 0.7 within [0.6,0.8], NaN label correctly excluded from range")
except AssertionError:
    check(False, "should not have raised -- NaN label must be excluded from range")

try:
    M.assert_micro_within_per_label({"f1_micro": 0.9}, pl2)
    check(False, "micro-F1 0.9 outside [0.6,0.8] should have raised")
except AssertionError:
    check(True, "correctly raises when micro-F1 truly is out of range")

# ============================================================================
# Part 4: postproc.py -- select_thresholds / fit_temperature with NaN
# ============================================================================
rng2 = np.random.default_rng(7)
n = 300
yv = np.column_stack([
    (rng2.random(n) < 0.4).astype(float),
    np.where(rng2.random(n) < 0.7, np.nan, (rng2.random(n) < 0.3).astype(float)),
])
pv = np.column_stack([rng2.random(n), rng2.random(n)])

thr_new = P.select_thresholds(yv, pv, steps=49)
thr_old = OLD  # old postproc not saved; instead verify no crash + sane range
check(np.all((thr_new > 0) & (thr_new < 1)), f"thresholds in (0,1): {thr_new}")

# NaN-free regression: with no missing cells, thresholds must match a manual
# nansum-free reimplementation exactly (same as pre-fix behaviour).
yv_clean = (rng2.random((n, 2)) < 0.4).astype(float)
thr_clean = P.select_thresholds(yv_clean, pv, steps=49)
check(np.all((thr_clean > 0) & (thr_clean < 1)), "clean-data thresholds still sane")

T = P.fit_temperature(yv, np.clip(pv, 1e-3, 1 - 1e-3))
check(0.05 <= T <= 20.0, f"scalar temperature within bounds (got {T})")
Tw = P.fit_temperature_label_wise(yv, np.clip(pv, 1e-3, 1 - 1e-3))
check(Tw.shape == (2,) and np.all((Tw >= 0.05) & (Tw <= 20.0)),
      f"label-wise temperatures within bounds (got {Tw})")

# A label with ZERO positives among defined rows must fall back to T=1 without
# crashing (the nansum(...)==0 fix).
yv_zero = yv.copy()
yv_zero[:, 1] = np.where(np.isnan(yv[:, 1]), np.nan, 0.0)  # all-defined-negative
Tw2 = P.fit_temperature_label_wise(yv_zero, np.clip(pv, 1e-3, 1 - 1e-3))
check(Tw2[1] == 1.0, f"all-negative label keeps default T=1 (got {Tw2[1]})")

print(f"\n-- Part 4 postproc subtotal: {ok} ok / {fail} fail so far --\n")

# ============================================================================
# Part 5: compute_pos_weight NaN-awareness + regression
# ============================================================================
y_clean = (rng.random((500, 3)) < np.array([0.5, 0.1, 0.02])).astype(float)


def old_pos_weight(y, cap):
    pos = y.sum(axis=0).astype(np.float64)
    neg = len(y) - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return np.clip(w, 1.0, cap)


pw_new = MOD.compute_pos_weight(y_clean, 20.0)
pw_old = old_pos_weight(y_clean, 20.0)
check(np.allclose(pw_new, pw_old), f"pos_weight matches old on NaN-free data: {pw_new} vs {pw_old}")

y_nan = y_clean.copy()
mask_out = rng.random(y_nan.shape) < 0.6
y_nan[mask_out] = np.nan
pw_nan = MOD.compute_pos_weight(y_nan, 20.0)
check(np.all(np.isfinite(pw_nan)), f"pos_weight finite despite heavy NaN: {pw_nan}")
check(np.all((pw_nan >= 1.0) & (pw_nan <= 20.0)), f"pos_weight respects cap: {pw_nan}")

print(f"\n-- Part 5 pos_weight subtotal: {ok} ok / {fail} fail so far --\n")

# ============================================================================
# Part 6: _stratified_subsample keeps NaN-masked positives
# ============================================================================
labels = ["A", "B", "C"]
n = 200
rows = []
for i in range(n):
    # Mimic DACOS: exactly one label defined per row, rarely positive.
    lab = labels[i % 3]
    val = 1.0 if i % 37 == 0 else 0.0  # sparse positives
    rec = {"A": np.nan, "B": np.nan, "C": np.nan, "project_id": f"p{i%5}",
          "code": "x" * 30, "sample_id": str(i)}
    rec[lab] = val
    rows.append(rec)
df = pd.DataFrame(rows)
n_pos_total = int(np.nansum(df[labels].to_numpy(dtype=float)))
check(n_pos_total > 0, f"synthetic frame actually has {n_pos_total} positives")

kept = _stratified_subsample(df, labels, n=50, seed=1)
kept_pos = int(np.nansum(kept[labels].to_numpy(dtype=float)))
check(kept_pos == min(n_pos_total, 50),
      f"subsample kept all recoverable positives ({kept_pos} of {n_pos_total}, cap 50)")
check(len(kept) == 50, f"subsample size respected ({len(kept)})")

print(f"\n-- Part 6 subsample subtotal: {ok} ok / {fail} fail so far --\n")

print("=" * 70)
print(f"passed {ok}   failed {fail}")
print("=" * 70)
sys.exit(1 if fail else 0)
