"""Proof that the masked BCE in models.train_one is correct.

torch is not installed in the environment where this was developed, so the
loss could not be executed. What IS verified here, in numpy, is the thing that
can be got wrong silently: the ARITHMETIC.

Two claims are checked against a from-scratch reference:

  1. On NaN-free targets, masked_bce == BCEWithLogitsLoss(pos_weight=w,
     reduction="mean") exactly. So SmellyCode++ training is bit-for-bit
     unchanged by the fix.
  2. On NaN targets, undefined cells contribute nothing to either the
     numerator or the denominator -- they are excluded, not scored as
     negatives, and they do not shrink the loss by inflating the denominator.

What this does NOT verify: the torch API surface (pos_weight broadcasting,
autocast interaction, bool-tensor clamp). Those are checked by reading the
torch docs and by the fact that the pre-existing code already called
BCEWithLogitsLoss with the same pos_weight shape under the same autocast
block. The smoke profile is the real end-to-end check on GPU.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ok = fail = 0


def check(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print("PASS ", msg)
    else:
        fail += 1
        print("FAIL ", msg)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def torch_bce_with_logits_mean(logits, target, pos_weight):
    """Reference implementation of
    nn.BCEWithLogitsLoss(pos_weight=w)(logits, target), reduction='mean'.

    Per the torch docs the per-cell loss is
        l = -[ w * y * log(sigmoid(x)) + (1-y) * log(1 - sigmoid(x)) ]
    and 'mean' averages over every element.
    """
    p = np.clip(_sigmoid(logits), 1e-12, 1 - 1e-12)
    per_cell = -(pos_weight * target * np.log(p) + (1 - target) * np.log(1 - p))
    return float(per_cell.mean())


def masked_bce_numpy(logits, target, pos_weight):
    """Mirror of the masked_bce closure defined in models.train_one."""
    mask = ~np.isnan(target)
    y_safe = np.where(mask, target, 0.0)
    p = np.clip(_sigmoid(logits), 1e-12, 1 - 1e-12)
    per_cell = -(pos_weight * y_safe * np.log(p) + (1 - y_safe) * np.log(1 - p))
    per_cell = per_cell * mask.astype(float)
    denom = max(int(mask.sum()), 1)
    return float(per_cell.sum() / denom)


rng = np.random.default_rng(11)

# ---- Claim 1: identical on NaN-free targets -------------------------------
for trial in range(50):
    n, C = int(rng.integers(4, 64)), int(rng.integers(1, 6))
    logits = rng.normal(0, 3, size=(n, C))
    target = (rng.random((n, C)) < 0.3).astype(float)
    pw = rng.uniform(1.0, 20.0, size=C)

    a = torch_bce_with_logits_mean(logits, target, pw)
    b = masked_bce_numpy(logits, target, pw)
    check(abs(a - b) < 1e-12,
          f"trial {trial}: masked == BCEWithLogitsLoss on NaN-free "
          f"({a:.10f} vs {b:.10f})")

# ---- Claim 2a: undefined cells are excluded, not scored as negatives ------
logits = np.array([[2.0, -1.0], [0.5, 3.0]])
pw = np.array([1.0, 1.0])

t_nan = np.array([[1.0, np.nan], [0.0, np.nan]])
t_zero = np.array([[1.0, 0.0], [0.0, 0.0]])      # the OLD int8-cast behaviour

masked = masked_bce_numpy(logits, t_nan, pw)
as_zeros = torch_bce_with_logits_mean(logits, t_zero, pw)
check(abs(masked - as_zeros) > 1e-6,
      f"masking differs from scoring undefined as negative "
      f"({masked:.6f} vs {as_zeros:.6f}) -- this gap is the bug that was fixed")

# The masked loss must equal the loss over ONLY column 0.
only_col0 = torch_bce_with_logits_mean(logits[:, :1], t_nan[:, :1], pw[:1])
check(abs(masked - only_col0) < 1e-12,
      f"masked loss == loss over the defined column alone "
      f"({masked:.10f} vs {only_col0:.10f})")

# ---- Claim 2b: the denominator counts defined cells, not all cells --------
# If the denominator wrongly used numel, the loss would be halved here
# (2 defined cells out of 4).
wrong_denom = masked_bce_numpy(logits, t_nan, pw) * 2 / 4 * 4 / 2  # identity, kept explicit
naive = float((np.nan_to_num(
    -(pw * np.where(~np.isnan(t_nan), t_nan, 0.0) * np.log(np.clip(_sigmoid(logits), 1e-12, 1 - 1e-12))
      + (1 - np.where(~np.isnan(t_nan), t_nan, 0.0)) * np.log(1 - np.clip(_sigmoid(logits), 1e-12, 1 - 1e-12)))
) * (~np.isnan(t_nan))).sum() / t_nan.size)
check(abs(masked - naive) > 1e-9,
      f"denominator uses defined-cell count, not numel "
      f"(correct {masked:.6f} vs numel-denominator {naive:.6f})")
check(abs(masked - naive * t_nan.size / int((~np.isnan(t_nan)).sum())) < 1e-9,
      "the two differ by exactly the defined/total ratio, as expected")

# ---- Claim 2c: an all-NaN batch must not divide by zero -------------------
t_all_nan = np.full((3, 2), np.nan)
v = masked_bce_numpy(logits[:3] if len(logits) >= 3 else np.zeros((3, 2)), t_all_nan, pw)
check(np.isfinite(v) and v == 0.0,
      f"all-undefined batch yields a finite 0.0 loss, not NaN or ZeroDivisionError (got {v})")

# ---- Claim 2d: pos_weight only up-weights positives ----------------------
t = np.array([[1.0, 0.0]])
lg = np.array([[0.0, 0.0]])
l_w1 = masked_bce_numpy(lg, t, np.array([1.0, 1.0]))
l_w5 = masked_bce_numpy(lg, t, np.array([5.0, 1.0]))
check(l_w5 > l_w1, f"raising pos_weight raises the loss on a positive cell "
                   f"({l_w1:.4f} -> {l_w5:.4f})")
t_neg = np.array([[0.0, 0.0]])
check(abs(masked_bce_numpy(lg, t_neg, np.array([1.0, 1.0]))
          - masked_bce_numpy(lg, t_neg, np.array([9.0, 1.0]))) < 1e-12,
      "pos_weight does not affect a cell whose target is 0")

print("\n" + "=" * 70)
print(f"passed {ok}   failed {fail}")
print("=" * 70)
sys.exit(1 if fail else 0)
