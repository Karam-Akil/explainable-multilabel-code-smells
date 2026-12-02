import os, sys, numpy as np, pandas as pd, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmes_pipeline.data import clean_and_audit
from cmes_pipeline.config import Config

ok = fail = 0
def check(c, m):
    global ok, fail
    if c: ok += 1; print("PASS ", m)
    else: fail += 1; print("FAIL ", m)

LAB = ["A", "B", "C"]
# 12 elements, 4 projects. Column C is undefined (NaN) on half of them,
# exactly like a DACOS label that does not apply at that granularity.
n = 12
df = pd.DataFrame({
    "dataset": "dacos",
    "sample_id": [str(i) for i in range(n)],
    "project_id": [f"p{i % 4}" for i in range(n)],
    "code": [f"class K{i} {{ int x{i}; void m() {{ }} }}" for i in range(n)],
    "A": [1.0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    "B": [0.0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "C": [np.nan]*6 + [1.0, 0, 0, 0, 0, 0],
})
cfg = Config(profile="smoke", root=tempfile.mkdtemp())
out, rep = clean_and_audit(df, LAB, cfg)

check(rep.dataset == "dacos", "dataset carried through")
check(rep.n_raw == n, f"n_raw={rep.n_raw}")
check(rep.cross_split_hash_overlap == 0, "no cross-split hash overlap")

# C: 1 positive out of 6 defined -> 0.1667, NOT 1/12 = 0.0833
check(abs(rep.label_prevalence["C"] - 1/6) < 1e-9,
      f"prevalence over DEFINED cells: C={rep.label_prevalence['C']:.4f} (expect 0.1667)")
check(abs(rep.label_prevalence["A"] - 2/12) < 1e-9,
      f"prevalence A={rep.label_prevalence['A']:.4f}")

tot_def = sum(rep.label_defined[s]["C"] for s in ("train","val","test"))
check(tot_def == 6, f"defined count for C = {tot_def} (expect 6)")
tot_pos = sum(rep.label_positives[s]["C"] for s in ("train","val","test"))
check(tot_pos == 1, f"positive count for C = {tot_pos} (expect 1)")

check(np.isfinite(rep.label_cardinality), f"cardinality finite: {rep.label_cardinality}")
check(np.isfinite(rep.label_density), f"density finite: {rep.label_density}")
check(0 <= rep.label_density <= 1, f"density in [0,1]: {rep.label_density:.4f}")

d = rep.to_dict()
for k in ("dataset","n_raw","n_after_clean","n_dropped_duplicate","n_projects",
          "split_counts","split_projects","label_positives","label_defined",
          "label_prevalence","label_cardinality","label_density",
          "cross_split_hash_overlap"):
    check(k in d, f"to_dict has {k!r}")


# ============================================================================
# Duplicate MERGING (not dropping): identical code must keep every verdict.
# This is what recovered the 60% of Feature Envy and 67% of Long Method
# positives that keep="first" was discarding on SmellyCode++.
# ============================================================================
LAB2 = ["A", "B", "C"]
_code = "public class K { int x; void m(int a, int b) { if (a>b) return; } }"
_rows = []
for _i, (_lab, _val) in enumerate([("A", 1.0), ("B", 0.0), ("C", 1.0)]):
    _r = {"dataset": "dacos", "sample_id": f"s{_i}", "project_id": "p0",
          "code": _code, "granularity": "class", "A": np.nan, "B": np.nan, "C": np.nan}
    _r[_lab] = _val
    _rows.append(_r)
for _j in range(6):
    _rows.append({"dataset": "dacos", "sample_id": f"d{_j}", "project_id": f"p{_j%3+1}",
                  "code": f"class Z{_j} {{ int y{_j}; void n{_j}() {{ }} }}",
                  "granularity": "class", "A": 0.0, "B": np.nan, "C": np.nan})
_df = pd.DataFrame(_rows)

_cfg_m = Config(profile="smoke", root=tempfile.mkdtemp())
_out_m, _rep_m = clean_and_audit(_df, LAB2, _cfg_m)
_merged = _out_m[_out_m["code"] == _code].iloc[0]
check(len(_out_m) == 7, f"3 identical rows collapse to 1 (total {len(_out_m)})")
check(_merged["A"] == 1.0 and _merged["B"] == 0.0 and _merged["C"] == 1.0,
      f"merged element keeps all three verdicts "
      f"(A={_merged['A']} B={_merged['B']} C={_merged['C']})")
check(_rep_m.label_positives_before_dedup["C"] == _rep_m.label_positives_after_dedup["C"],
      "no positives lost to deduplication under merge")

_cfg_f = Config(profile="smoke", root=tempfile.mkdtemp())
_cfg_f.dedup_strategy = "first"
_out_f, _rep_f = clean_and_audit(_df, LAB2, _cfg_f)
check(_rep_f.label_positives_after_dedup["C"] == 0,
      "legacy keep-first DOES lose the positive (documents the old bug)")
check(_rep_m.label_positives_after_dedup["C"] > _rep_f.label_positives_after_dedup["C"],
      "merge strictly preserves more positives than keep-first")

# conflicting duplicates are counted, not silently resolved
_conf_rows = [
    {"dataset": "smellycode", "sample_id": "c0", "project_id": "p0", "code": _code,
     "granularity": "class", "A": 1.0, "B": 0.0, "C": 0.0},
    {"dataset": "smellycode", "sample_id": "c1", "project_id": "p1", "code": _code,
     "granularity": "class", "A": 0.0, "B": 0.0, "C": 0.0},
]
for _j in range(6):
    _conf_rows.append({"dataset": "smellycode", "sample_id": f"e{_j}",
                       "project_id": f"p{_j%3+1}",
                       "code": f"class W{_j} {{ int q{_j}; void r{_j}() {{ }} }}",
                       "granularity": "class", "A": 0.0, "B": 0.0, "C": 0.0})
_cfg_c = Config(profile="smoke", root=tempfile.mkdtemp())
_out_c, _rep_c = clean_and_audit(pd.DataFrame(_conf_rows), LAB2, _cfg_c)
check(_rep_c.label_duplicate_conflicts.get("A", 0) == 1,
      f"disagreeing duplicate counted as a conflict "
      f"(got {_rep_c.label_duplicate_conflicts})")
check(_rep_c.label_duplicate_conflicts.get("B", 0) == 0,
      "agreeing duplicate is not counted as a conflict")

# split-quality warnings fire on a one-project partition
check(any("only 1 project" in w for w in _rep_m.split_warnings),
      f"single-project partition warned (got {_rep_m.split_warnings})")

print("\n" + "="*56); print(f"passed {ok}   failed {fail}"); print("="*56)
sys.exit(1 if fail else 0)
