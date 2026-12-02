"""Offline verification of every GPU-free component, using synthetic data.

Run with:  python -m tests.test_offline
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from cmes_pipeline.config import Config
from cmes_pipeline.data import clean_and_audit, code_hash, normalise_code
from cmes_pipeline.metrics import (
    assert_micro_within_per_label,
    bootstrap_ci,
    expected_calibration_error,
    multilabel_metrics,
    per_label_metrics,
)
from cmes_pipeline.postproc import (
    aggregate_chunks,
    apply_aggregator,
    apply_temperature,
    calibration_report,
    fit_temperature,
    select_thresholds,
    threshold_ablation,
    verify_ranking_preserved,
)
from cmes_pipeline.stats import (
    cliffs_delta,
    compare_explainers,
    compare_models,
    holm_bonferroni,
    hypothesis_verdict,
    per_element_f1,
)

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


# --------------------------------------------------------------------------
def synth(n=1200, C=4, seed=0, imbalance=(0.45, 0.20, 0.06, 0.02)):
    """Imbalanced multi-label data with a well-ranked but badly-thresholded model,
    which is exactly the regime that crushes macro-F1 at a fixed 0.5 cut-off."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n, C), dtype=np.int8)
    for c in range(C):
        y[:, c] = (rng.random(n) < imbalance[c]).astype(np.int8)
    # informative but badly-scaled scores: positives shifted up, all squashed low
    logit = rng.normal(-3.0, 1.0, size=(n, C)) + 2.2 * y
    prob = 1 / (1 + np.exp(-logit))
    return y, prob


def test_normalisation():
    print("\n[data] normalisation and hashing")
    a = "int x = 1; // comment\n\n  int y = 2;"
    b = "int x = 1;\nint y = 2;"
    check("comments and whitespace normalised away", normalise_code(a) == normalise_code(b),
          f"{normalise_code(a)!r} vs {normalise_code(b)!r}")
    check("hash agrees after normalisation", code_hash(a) == code_hash(b))
    check("raw hash differs", code_hash(a, False) != code_hash(b, False))


def test_split_and_audit():
    print("\n[data] project-wise split and audit (R1)")
    rng = np.random.default_rng(1)
    rows = []
    for p in range(24):
        for i in range(rng.integers(20, 90)):
            rows.append(
                {
                    "sample_id": f"s{p}_{i}",
                    "project_id": f"proj{p}",
                    "code": f"class C{p}_{i} {{ int v = {i}; void m() {{ }} }}",
                    "granularity": "class",
                    "dataset": "smellycode",
                    "God Class": int(rng.random() < 0.3),
                    "Data Class": int(rng.random() < 0.2),
                    "Feature Envy": int(rng.random() < 0.08),
                    "Long Method": int(rng.random() < 0.04),
                }
            )
    df = pd.DataFrame(rows)
    cfg = Config(profile="smoke", root="/tmp/cmes_test")
    cfg.max_train_elements = None
    labels = ["God Class", "Data Class", "Feature Envy", "Long Method"]
    out, rep = clean_and_audit(df, labels, cfg)

    check("no cross-split hash overlap", rep.cross_split_hash_overlap == 0,
          str(rep.cross_split_hash_overlap))
    proj_split = out.groupby("project_id")["split"].nunique()
    check("every project in exactly one split", int(proj_split.max()) == 1)
    check("all three splits populated",
          all(rep.split_counts[s] > 0 for s in ("train", "val", "test")),
          str(rep.split_counts))
    total = sum(rep.split_counts.values())
    test_frac = rep.split_counts["test"] / total
    check("test fraction near target", 0.05 < test_frac < 0.30, f"{test_frac:.3f}")
    check("cardinality sane", 0 <= rep.label_cardinality <= len(labels),
          str(rep.label_cardinality))

    # duplicates must be removed
    dup = pd.concat([df, df.head(50)], ignore_index=True)
    _, rep2 = clean_and_audit(dup, labels, cfg)
    check("duplicates dropped", rep2.n_dropped_duplicate >= 50, str(rep2.n_dropped_duplicate))


def test_aggregators():
    print("\n[postproc] aggregation operators (R4)")
    p = np.array([[0.1, 0.9], [0.4, 0.2], [0.3, 0.5]])
    mx = apply_aggregator(p, "max")
    mn = apply_aggregator(p, "mean")
    nor = apply_aggregator(p, "noisy_or")
    check("max correct", np.allclose(mx, [0.4, 0.9]))
    check("mean correct", np.allclose(mn, p.mean(axis=0)))
    expected_nor = 1 - np.prod(1 - p, axis=0)
    check("noisy-OR correct", np.allclose(nor, expected_nor), f"{nor} vs {expected_nor}")
    check("noisy-OR >= max", np.all(nor >= mx - 1e-9))
    check("mean <= max", np.all(mn <= mx + 1e-9))

    # softmax interpolates between mean (tau -> inf) and max (tau -> 0)
    hot = apply_aggregator(p, "softmax", 0.01)
    cold = apply_aggregator(p, "softmax", 1000.0)
    check("softmax tau->0 approaches max", np.allclose(hot, mx, atol=1e-3), str(hot))
    check("softmax tau->inf approaches mean", np.allclose(cold, mn, atol=1e-3), str(cold))

    # single window: every operator is the identity
    single = np.array([[0.37, 0.62]])
    for op in ("max", "mean", "noisy_or", "softmax"):
        check(f"K=1 identity for {op}",
              np.allclose(apply_aggregator(single, op, 0.25), single[0]))


def test_chunk_aggregation():
    print("\n[postproc] chunk-to-element aggregation")
    chunk = np.array([[0.1, 0.2], [0.8, 0.3], [0.5, 0.5], [0.2, 0.9], [0.4, 0.1]])
    eidx = np.array([0, 0, 1, 2, 2])
    prob, counts = aggregate_chunks(chunk, eidx, "max")
    check("element count", prob.shape == (3, 2), str(prob.shape))
    check("counts correct", np.array_equal(counts, [2, 1, 2]), str(counts))
    check("element 0 max", np.allclose(prob[0], [0.8, 0.3]), str(prob[0]))
    check("element 1 passthrough", np.allclose(prob[1], [0.5, 0.5]))
    check("element 2 max", np.allclose(prob[2], [0.4, 0.9]), str(prob[2]))

    # order independence
    order = np.array([4, 2, 0, 3, 1])
    prob2, counts2 = aggregate_chunks(chunk[order], eidx[order], "max")
    check("aggregation order-independent", np.allclose(prob, prob2) and np.array_equal(counts, counts2))


def test_thresholds():
    print("\n[postproc] threshold selection (R5)")
    y, prob = synth(seed=2)
    n = len(y)
    yv, pv = y[: n // 2], prob[: n // 2]
    yt, pt = y[n // 2 :], prob[n // 2 :]
    thr = select_thresholds(yv, pv, steps=99)
    check("one threshold per label", thr.shape == (y.shape[1],))
    check("thresholds within (0,1)", np.all((thr > 0) & (thr < 1)), str(thr))

    ab = threshold_ablation(yt, pt, thr)
    default_macro = ab["default_0.5"]["f1_macro"]
    tuned_macro = ab["validation_tuned"]["f1_macro"]
    check("tuning improves macro-F1 on imbalanced data",
          tuned_macro > default_macro,
          f"default={default_macro:.4f} tuned={tuned_macro:.4f}")
    check("ranking metrics unchanged by thresholding",
          np.isclose(ab["default_0.5"]["roc_auc_macro"], ab["validation_tuned"]["roc_auc_macro"]))
    print(f"        macro-F1 0.5 -> tuned : {default_macro:.4f} -> {tuned_macro:.4f}")


def test_micro_guard():
    print("\n[metrics] micro-F1 mediant guard")
    y, prob = synth(seed=3)
    thr = np.full(y.shape[1], 0.5)
    m = multilabel_metrics(y, prob, thr)
    pl = per_label_metrics(y, prob, thr, [f"L{i}" for i in range(y.shape[1])])
    ok = True
    try:
        assert_micro_within_per_label(m, pl)
    except AssertionError:
        ok = False
    check("real run passes the guard", ok)

    bad_metrics = dict(m)
    bad_metrics["f1_micro"] = 0.965
    bad_pl = [dict(r) for r in pl]
    for r, v in zip(bad_pl, [0.78, 0.72, 0.60, 0.68]):
        r["f1"] = v
    caught = False
    try:
        assert_micro_within_per_label(bad_metrics, bad_pl)
    except AssertionError:
        caught = True
    check("the historical 0.965 / max-0.83 inconsistency is caught", caught)


def synth_overconfident(n=2000, C=4, seed=4, sharpen=2.5):
    """Realistic regime: a network whose ranking is good but whose probabilities
    are over-confident. Labels are drawn from the TRUE probability, then the
    model output is sharpened, which is what temperature scaling exists to undo."""
    rng = np.random.default_rng(seed)
    logit_true = rng.normal(-1.2, 1.6, size=(n, C))
    p_true = 1 / (1 + np.exp(-logit_true))
    y = (rng.random((n, C)) < p_true).astype(np.int8)
    prob = 1 / (1 + np.exp(-logit_true * sharpen))
    return y, prob


def test_calibration():
    print("\n[postproc] temperature scaling (R6)")
    y, prob = synth_overconfident(seed=4, sharpen=2.5)
    n = len(y)
    yv, pv = y[: n // 2], prob[: n // 2]
    yt, pt = y[n // 2 :], prob[n // 2 :]
    T = fit_temperature(yv, pv)
    check("temperature positive and finite", 0 < T < 20, str(T))

    rep = calibration_report(yv, pv, yt, pt, n_bins=15)
    check("ECE improves on over-confident input", rep["ece_after"] < rep["ece_before"],
          f"{rep['ece_before']:.4f} -> {rep['ece_after']:.4f}")
    check("recovers a temperature near the true sharpening", 1.8 < T < 3.2, f"T={T:.3f}")
    check("ece_improved flag agrees", rep["ece_improved"] is True)
    check("Brier improves or holds", rep["brier_after"] <= rep["brier_before"] + 1e-6,
          f"{rep['brier_before']:.4f} -> {rep['brier_after']:.4f}")
    print(f"        T={T:.3f}  ECE {rep['ece_before']:.4f} -> {rep['ece_after']:.4f}")

    cal = apply_temperature(pt, T)
    check("ranking preserved by temperature scaling", verify_ranking_preserved(pt, cal))
    before = multilabel_metrics(yt, pt, np.full(y.shape[1], 0.5))
    after = multilabel_metrics(yt, cal, np.full(y.shape[1], 0.5))
    check("ROC-AUC unchanged after calibration",
          np.isclose(before["roc_auc_macro"], after["roc_auc_macro"], atol=1e-9),
          f"{before['roc_auc_macro']} vs {after['roc_auc_macro']}")

    # a perfectly calibrated input should not be made worse
    rng = np.random.default_rng(5)
    p_perfect = rng.random((2000, 2))
    y_perfect = (rng.random((2000, 2)) < p_perfect).astype(np.int8)
    ece0 = expected_calibration_error(y_perfect, p_perfect, 15)
    T2 = fit_temperature(y_perfect, p_perfect)
    ece1 = expected_calibration_error(y_perfect, apply_temperature(p_perfect, T2), 15)
    check("calibrated input stays calibrated", ece1 <= ece0 + 0.01, f"{ece0:.4f} -> {ece1:.4f}")


def test_bootstrap_and_stats():
    print("\n[stats] bootstrap and paired tests (R9)")
    y, prob = synth(seed=6)
    thr = np.full(y.shape[1], 0.5)
    point, lo, hi = bootstrap_ci(y, prob, thr, "f1_macro", n_boot=300, seed=1)
    check("CI brackets the point estimate", lo <= point <= hi, f"{lo:.3f} {point:.3f} {hi:.3f}")

    adj = holm_bonferroni([0.01, 0.04, 0.03])
    check("Holm adjusted >= raw", np.all(adj >= np.array([0.01, 0.04, 0.03]) - 1e-12), str(adj))
    check("Holm monotone in rank order", adj[0] <= adj[2] <= adj[1], str(adj))
    check("Holm smallest is m*p", np.isclose(adj[0], 0.03), str(adj[0]))

    # a genuinely better model must be detected
    rng = np.random.default_rng(7)
    prob_better = np.clip(prob + 0.25 * y + rng.normal(0, 0.01, prob.shape), 0.001, 0.999)
    rows = compare_models(
        y, {"good": (prob_better, thr), "base": (prob, thr)}, n_boot=300, seed=2
    )
    check("one pairwise row", len(rows) == 1)
    r = rows[0]
    check("difference favours the better model", r["difference"] > 0, str(r["difference"]))
    check("detected as significant", r["p_bootstrap_adj"] < 0.05, str(r["p_bootstrap_adj"]))
    check("verdict wording", hypothesis_verdict(r["p_bootstrap_adj"], r["difference"]) == "supported")

    # identical models must NOT be called significant
    rows_null = compare_models(y, {"a": (prob, thr), "b": (prob.copy(), thr)}, n_boot=300, seed=3)
    check("identical models not significant", rows_null[0]["p_bootstrap_adj"] > 0.05,
          str(rows_null[0]["p_bootstrap_adj"]))
    check("null verdict", hypothesis_verdict(rows_null[0]["p_bootstrap_adj"], 0.0) == "not supported")

    pe = per_element_f1(y, prob, thr)
    check("per-element F1 in range", np.all((pe >= 0) & (pe <= 1)))

    exp_rows = compare_explainers(
        {"ig": list(rng.normal(0.7, 0.05, 40)), "lime": list(rng.normal(0.5, 0.05, 40))}
    )
    check("explainer comparison returns a verdict", exp_rows[0]["better"] == "ig", str(exp_rows[0]))
    check("cliffs delta bounded", -1 <= cliffs_delta([1, 2, 3], [0, 1, 2]) <= 1)


def test_large_sample_statistics():
    """Guards the two failures seen in a real run's artifacts.

    effect_size_r came back as -Infinity because z was recovered from the
    p-value, and with 14k paired elements that p-value underflows to exactly
    0.0 (norm.isf(0) = inf). And a fitted temperature of 19.999999 was reported
    as if converged when it had actually been pinned to the search bound.
    """
    from cmes_pipeline.stats import wilcoxon_paired
    from cmes_pipeline.postproc import fit_temperature

    rng = np.random.default_rng(0)
    for n in (14117, 6000, 500):
        a = rng.random(n)
        b = a - 0.05 + rng.normal(0, 0.01, n)
        r = wilcoxon_paired(a, b)
        check(f"n={n}: effect size finite", np.isfinite(r["effect_size_r"]),
              str(r["effect_size_r"]))
        check(f"n={n}: effect size in range", abs(r["effect_size_r"]) <= 1.5,
              str(r["effect_size_r"]))
        check(f"n={n}: underflow flagged", "p_underflow" in r)

    ident = wilcoxon_paired(np.arange(50.0), np.arange(50.0))
    check("identical inputs -> zero effect", ident["effect_size_r"] == 0.0)
    check("identical inputs -> p=1", ident["p_value"] == 1.0)
    short = wilcoxon_paired([1.0, 2.0], [1.0, 3.0])
    check("fewer than 3 pairs -> NaN", np.isnan(short["effect_size_r"]))

    y = (rng.random((400, 2)) < 0.03).astype(float)
    p = np.clip(rng.random((400, 2)) * 0.9 + 0.05, 1e-3, 1 - 1e-3)
    T = fit_temperature(y, p)
    check("temperature inside search bounds", 0.05 <= T <= 20.0, f"{T:.3f}")


def main() -> int:
    print("=" * 68)
    print("CMES pipeline - offline component verification")
    print("=" * 68)
    test_normalisation()
    test_split_and_audit()
    test_aggregators()
    test_chunk_aggregation()
    test_thresholds()
    test_micro_guard()
    test_calibration()
    test_bootstrap_and_stats()
    test_large_sample_statistics()
    print("\n" + "=" * 68)
    print(f"passed {PASS}   failed {FAIL}")
    print("=" * 68)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
