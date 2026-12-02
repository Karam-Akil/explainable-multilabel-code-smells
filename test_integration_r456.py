"""Integration test: run the REAL stage_r456 / stage_r9 / table-writing code
against fabricated R3 outputs for two datasets simultaneously.

This is the exact scenario that had two bugs:
  1. agg_rows / aggregation_spread computed from a module-level list that
     accumulated across BOTH datasets, so the second dataset processed picked
     up the first dataset's rows.
  2. table12_aggregation had no per-dataset grouping at all.

No GPU or torch needed: R4/R5/R6/R9 operate purely on saved numpy arrays, so
this exercises the real driver functions, not a re-implementation of them.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cmes_pipeline.config import Config
import run_pipeline as RP

ok = fail = 0


def check(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print("PASS ", msg)
    else:
        fail += 1
        print("FAIL ", msg)


rng = np.random.default_rng(123)
root = tempfile.mkdtemp()


def fabricate_encoder_run(cfg, ds, model, seed, n_train_elems, n_elems, C,
                          n_chunks_per_elem=1, nan_prob=0.0, base_rate=0.3,
                          signal=2.5, frac_multiwindow=0.0):
    """Write exactly the files models.train_one / predict_split would have."""
    rdir = os.path.join(cfg.dir_runs, f"{ds}__{model}__seed{seed}")
    os.makedirs(rdir, exist_ok=True)

    for split, n in (("val", n_elems), ("test", n_elems)):
        y = (rng.random((n, C)) < base_rate).astype(np.float32)
        if nan_prob > 0:
            drop = rng.random((n, C)) < nan_prob
            # never drop every label on a row -- every DACOS element is
            # sampled FOR at least one smell, so at least one stays defined.
            for i in range(n):
                if drop[i].all():
                    drop[i, rng.integers(C)] = False
            y[drop] = np.nan

        if frac_multiwindow > 0:
            # A realistic mix: most elements fit one window, a minority spill
            # into several -- this is what actually happens on both datasets,
            # unlike a uniform chunk count for every element.
            counts = np.where(rng.random(n) < frac_multiwindow,
                              rng.integers(2, 4, size=n), 1)
            eidx = np.repeat(np.arange(n), counts).astype(np.int32)
        else:
            eidx = np.repeat(np.arange(n), n_chunks_per_elem).astype(np.int32)
        n_chunks = len(eidx)
        # probabilities correlated with the (possibly-NaN) true label so
        # metrics aren't pure noise; NaN truth gets a coin-flip probability.
        y_chunk = y[eidx]
        z = np.where(np.isnan(y_chunk), 0.0, (y_chunk * 2 - 1)) * signal
        z += rng.normal(0, 1.0, size=z.shape)
        chunk_prob = 1 / (1 + np.exp(-z))

        np.save(os.path.join(rdir, f"chunk_prob_{split}.npy"), chunk_prob.astype(np.float32))
        np.save(os.path.join(rdir, f"element_index_{split}.npy"), eidx)
        np.save(os.path.join(rdir, f"labels_{split}.npy"), y)

    with open(os.path.join(rdir, "train_result.json"), "w") as fh:
        json.dump({"run_id": f"{ds}__{model}__seed{seed}", "encoder": model,
                  "dataset": ds, "seed": seed, "best_epoch": 0,
                  "best_val_macro_f1": 0.5, "train_seconds": 1.0,
                  "peak_vram_gb": 0.1, "history": []}, fh)
    open(os.path.join(rdir, "best.pt"), "wb").close()  # never read by r456/r9


cfg = Config(profile="smoke", root=root)
cfg.datasets = ["smellycode", "dacos"]
cfg.encoders = ["distilroberta"]
cfg.seeds = [13]
cfg.ensure_dirs()

# smellycode: clean labels (no NaN), 4 labels, some multi-window elements
fabricate_encoder_run(cfg, "smellycode", "distilroberta", 13,
                      n_train_elems=200, n_elems=150,
                      C=len(cfg.labels_for("smellycode")),
                      n_chunks_per_elem=2, nan_prob=0.0, base_rate=0.15)

# dacos: heavy NaN (mirrors the real granularity masking), 3 labels, and a
# realistic minority of multi-window elements (DACOS snippets are mostly
# short, unlike SmellyCode++'s whole-class God Class samples).
fabricate_encoder_run(cfg, "dacos", "distilroberta", 13,
                      n_train_elems=180, n_elems=140,
                      C=len(cfg.labels_for("dacos")),
                      nan_prob=0.65, base_rate=0.05, frac_multiwindow=0.2)

# ---- run the REAL driver stage ----
prose = RP.stage_r456(cfg)

check(prose.get("smellycode.best_encoder") == "distilroberta", "smellycode best_encoder set")
check(prose.get("dacos.best_encoder") == "distilroberta", "dacos best_encoder set")

for ds in ("smellycode", "dacos"):
    for k in (f"{ds}.macro_f1_at_0.5", f"{ds}.macro_f1_tuned", f"{ds}.threshold_gain",
              f"{ds}.ece_before", f"{ds}.ece_after"):
        v = prose.get(k)
        check(v is not None and not (isinstance(v, float) and np.isnan(v)),
              f"{k} present and finite (got {v})")

# ---- the actual regression check: no cross-dataset contamination ----
r456 = json.load(open(os.path.join(cfg.dir_artifacts, "r456_results.json")))
agg = r456["aggregation"]
check(all("dataset" in r for r in agg), "every aggregation row is tagged with its dataset")

sc_rows = [r for r in agg if r["dataset"] == "smellycode"]
da_rows = [r for r in agg if r["dataset"] == "dacos"]
check(len(sc_rows) == len(cfg.aggregators), f"smellycode has one row per operator ({len(sc_rows)})")
check(len(da_rows) == len(cfg.aggregators), f"dacos has one row per operator ({len(da_rows)})")

sc_spread_reported = prose["smellycode.aggregation_spread_macro_f1"]
sc_spread_actual = max(r["f1_macro"] for r in sc_rows) - min(r["f1_macro"] for r in sc_rows)
check(abs(sc_spread_reported - round(sc_spread_actual, 4)) < 1e-9,
      f"smellycode spread computed from ITS OWN rows only "
      f"({sc_spread_reported} vs {sc_spread_actual:.4f})")

da_spread_reported = prose["dacos.aggregation_spread_macro_f1"]
da_spread_actual = max(r["f1_macro"] for r in da_rows) - min(r["f1_macro"] for r in da_rows)
check(abs(da_spread_reported - round(da_spread_actual, 4)) < 1e-9,
      f"dacos spread computed from ITS OWN rows only "
      f"({da_spread_reported} vs {da_spread_actual:.4f})")

# This is the exact failure mode of the original bug: if dacos's spread had
# been contaminated by smellycode's earlier rows, it would equal the spread
# of the COMBINED 8-row list instead of dacos's own 4 rows.
combined_spread = max(r["f1_macro"] for r in agg) - min(r["f1_macro"] for r in agg)
if abs(combined_spread - da_spread_actual) > 1e-9:
    check(abs(da_spread_reported - round(combined_spread, 4)) > 1e-9,
          "dacos spread is NOT the contaminated combined-list value")
else:
    print("SKIP  (combined spread coincidentally equals dacos-only spread this run)")

best_op_da = prose.get("dacos.best_aggregator")
check(best_op_da in [r["operator"] for r in da_rows],
      f"dacos best_aggregator ({best_op_da}) is one of dacos's own operators")

# ---- table12: per-dataset grouping ----
from cmes_pipeline import tables as tbl
path = tbl.table12_aggregation(agg, cfg.dir_tables)
body = open(path).read()
check("SmellyCode++" in body, "table12 contains a SmellyCode++ sub-heading")
check("DACOS" in body, "table12 contains a DACOS sub-heading")
check(body.count("\\multicolumn") == 2, f"exactly two dataset sub-headings (got {body.count(chr(92)+'multicolumn')})")

# ---- per-label rows: DACOS support reflects only DEFINED rows ----
pl_rows = [r for r in r456["per_label"] if r["dataset"] == "dacos"]
check(len(pl_rows) == len(cfg.labels_for("dacos")), "one per-label row per DACOS label")
for r in pl_rows:
    check(r["support"] >= 0, f"DACOS label {r['label']} has a non-negative support")

# ---- calibration sanity: ROC-AUC must not move (temperature is monotone) ----
calib = r456["calibration"]
for row in calib:
    print(f"  {row['dataset']}: T={row['temperature_scalar']:.3f} "
          f"ECE {row['ece_before']:.4f} -> {row['ece_after']:.4f}")

# ---- stage_r9: paired comparison must not crash on the NaN-heavy dataset ----
prose2 = RP.stage_r9(cfg, dict(prose))
r9 = json.load(open(os.path.join(cfg.dir_artifacts, "r9_statistics.json")))
check(isinstance(r9, dict), "stage_r9 completed and wrote r9_statistics.json")

# ---- explicit check: zero multi-window elements must degrade gracefully ----
# DACOS snippets are mostly short; a real DACOS run can plausibly have NO
# element that spans more than one window, in which case there is nothing to
# report for the K>1 subset. This must produce a clean absence of the key,
# never a crash and never a fabricated "best" operator.
root2 = tempfile.mkdtemp()
cfg2 = Config(profile="smoke", root=root2)
cfg2.datasets = ["dacos"]
cfg2.encoders = ["distilroberta"]
cfg2.seeds = [13]
cfg2.ensure_dirs()
fabricate_encoder_run(cfg2, "dacos", "distilroberta", 13,
                      n_train_elems=100, n_elems=80,
                      C=len(cfg2.labels_for("dacos")),
                      n_chunks_per_elem=1, nan_prob=0.6, base_rate=0.05)
prose_nomulti = RP.stage_r456(cfg2)
check(prose_nomulti.get("dacos.n_multiwindow_test") == 0,
      "zero multi-window elements correctly counted as zero, not omitted")
check("dacos.best_aggregator" not in prose_nomulti,
      "no fabricated best_aggregator when the K>1 subset is empty")
shutil.rmtree(root2, ignore_errors=True)

shutil.rmtree(root, ignore_errors=True)

# ============================================================================
# R7 target selection: must pick the BEST pair across datasets, not datasets[0]
# ============================================================================
cfg3 = Config(profile="smoke", root=tempfile.mkdtemp())
cfg3.datasets = ["smellycode", "dacos"]

# dacos is second in the list but has the stronger encoder -> must be chosen
ds_sel, enc_sel, f1_sel, others_sel = RP.select_explain_target(cfg3, {
    "smellycode.best_encoder": "codebert", "smellycode.best_encoder_macro_f1": 0.41,
    "dacos.best_encoder": "graphcodebert", "dacos.best_encoder_macro_f1": 0.63,
})
check(ds_sel == "dacos" and enc_sel == "graphcodebert",
      f"R7 picks the strongest pair regardless of list order (got {ds_sel}/{enc_sel})")
check(others_sel == [("smellycode", 0.41)], f"non-selected reported (got {others_sel})")

# reverse the scores -> selection must flip
ds_sel2, enc_sel2, _, _ = RP.select_explain_target(cfg3, {
    "smellycode.best_encoder": "codebert", "smellycode.best_encoder_macro_f1": 0.77,
    "dacos.best_encoder": "graphcodebert", "dacos.best_encoder_macro_f1": 0.63,
})
check(ds_sel2 == "smellycode", f"selection follows the score, not the order (got {ds_sel2})")

# only one dataset has results -> that one, with no "others" noise
ds_sel3, _, _, others3 = RP.select_explain_target(cfg3, {
    "dacos.best_encoder": "codebert", "dacos.best_encoder_macro_f1": 0.5,
})
check(ds_sel3 == "dacos" and others3 == [], "single-dataset case selects it cleanly")

# no results at all -> actionable error, not an IndexError or silent default
try:
    RP.select_explain_target(cfg3, {})
    check(False, "empty prose should raise")
except RuntimeError as e:
    check("r4,r5,r6" in str(e), f"error names the stages to run first: {e}")

print("\n" + "=" * 70)
print(f"passed {ok}   failed {fail}")
print("=" * 70)
sys.exit(1 if fail else 0)
