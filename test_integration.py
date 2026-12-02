"""End-to-end test of the GPU-free path: R1 -> R2 -> R4/R5/R6 -> R9 -> tables.

R3 needs a GPU, so its *outputs* are fabricated here in exactly the on-disk
format `models.predict_split` writes. That exercises the orchestrator, the
artifact contract between stages, and every LaTeX table writer.

Run with:  python -m tests.test_integration
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from cmes_pipeline.config import Config
from cmes_pipeline.data import load_dataset

ROOT = "/tmp/cmes_integration"
PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


METRICS = [
    "Logical Lines", "Distinct Operators", "Distinct Operands", "Total Operators",
    "Total Operands", "Vocabulary", "Length", "Calculated Length", "Volume",
    "Difficulty", "Effort", "Time Required", "Bugs", "Cyclomatic Complexity",
]
LABELS = ["God Class", "Data Class", "Feature Envy", "Long Method"]


def make_csv(path: str, n_projects: int = 30, seed: int = 0) -> None:
    """Synthetic SmellyCode++-shaped CSV: metrics genuinely predict the labels,
    so the baseline should beat chance and the pipeline should not crash on
    degenerate columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_projects):
        for i in range(int(rng.integers(30, 80))):
            loc = int(rng.integers(5, 400))
            cc = int(rng.integers(1, 40))
            ops = int(rng.integers(5, 200))
            gc = int(loc > 220 and cc > 18)
            dc = int(loc < 40 and cc < 4)
            fe = int(rng.random() < 0.07)
            lm = int(loc > 150 and rng.random() < 0.5)
            body = " ".join(f"int v{j} = {j}; result += v{j};" for j in range(max(loc // 8, 2)))
            code = f"public class C{p}_{i} {{ // project {p}\n  void method{i}() {{ {body} }}\n}}"
            row = {
                "Code": code,
                "Project": f"proj{p:03d}",
                "Granularity": "class" if rng.random() < 0.5 else "method",
                "God Class": gc, "Data Class": dc, "Feature Envy": fe, "Long Method": lm,
            }
            vals = [loc, ops // 3, ops // 4, ops, ops - 5, ops // 2, loc * 3,
                    loc * 2.5, loc * 4.0, cc / 2.0, loc * cc, loc * cc / 18.0,
                    loc / 3000.0, cc]
            for m, v in zip(METRICS, vals):
                row[m] = v
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def fabricate_r3(cfg: Config, df: pd.DataFrame, encoder: str, quality: float, seed: int) -> None:
    """Write the artifacts `models.predict_split` would write, with a controllable
    signal level and multiple windows for the longer elements."""
    rng = np.random.default_rng(hash((encoder, seed)) % 2**32)
    d = os.path.join(cfg.dir_runs, f"smellycode__{encoder}__seed{seed}")
    os.makedirs(d, exist_ok=True)
    for split in ("val", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        y = sub[LABELS].to_numpy(dtype=np.int8)
        # longer code -> more windows, mirroring the real chunker
        counts = np.clip((sub["code"].str.len() // 900 + 1).to_numpy(), 1, 6)
        eidx = np.repeat(np.arange(len(sub)), counts).astype(np.int32)
        yc = y[eidx]
        logit = rng.normal(-2.6, 1.1, size=yc.shape) + quality * yc
        # deliberately over-confident, so calibration has something to fix
        prob = 1 / (1 + np.exp(-logit * 1.8))
        np.save(os.path.join(d, f"chunk_prob_{split}.npy"), prob.astype(np.float32))
        np.save(os.path.join(d, f"element_index_{split}.npy"), eidx)
        np.save(os.path.join(d, f"labels_{split}.npy"), y)
    with open(os.path.join(d, "train_result.json"), "w") as fh:
        fh.write('{"peak_vram_gb": 4.2, "run_id": "%s"}' % f"smellycode__{encoder}__seed{seed}")


def main() -> int:
    print("=" * 68)
    print("CMES pipeline - end-to-end integration (GPU-free path)")
    print("=" * 68)
    shutil.rmtree(ROOT, ignore_errors=True)

    csv_path = "/tmp/synthetic_smellycode.csv"
    make_csv(csv_path)
    check("synthetic dataset written", os.path.exists(csv_path))

    cfg = Config(profile="smoke", root=ROOT)
    cfg.smellycode_csv = csv_path
    cfg.datasets = ["smellycode"]
    cfg.encoders = ["codebert", "distilroberta"]
    cfg.seeds = [13, 21]
    cfg.max_train_elements = None
    cfg.bootstrap_n = 120
    cfg.ensure_dirs()

    import run_pipeline as rp

    # ---------------- R1 ----------------
    print("\n[R1]")
    frames = rp.stage_r1(cfg)
    df = frames["smellycode"]
    check("elements loaded", len(df) > 500, str(len(df)))
    check("audit written", os.path.exists(os.path.join(cfg.dir_artifacts, "r1_audit.json")))
    check("Table 7 written", os.path.exists(os.path.join(cfg.dir_tables, "table7_dataset_audit.tex")))
    proj_split = df.groupby("project_id")["split"].nunique()
    check("no project spans splits", int(proj_split.max()) == 1)
    check("metric columns detected", len([c for c in df.columns if c.startswith("metric::")]) == 14,
          str(len([c for c in df.columns if c.startswith('metric::')])))

    # ---------------- R2 ----------------
    print("\n[R2]")
    rp.stage_r2(cfg, frames)
    d = os.path.join(cfg.dir_runs, "smellycode__logistic_regression__seed13")
    check("baseline artifacts written", os.path.exists(os.path.join(d, "prob_test.npy")))
    pt = np.load(os.path.join(d, "prob_test.npy"))
    yt = np.load(os.path.join(d, "y_test.npy"))
    check("baseline probabilities shaped correctly", pt.shape == yt.shape, f"{pt.shape} {yt.shape}")
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(yt[:, 0], pt[:, 0]) if yt[:, 0].min() != yt[:, 0].max() else 0.5
    check("baseline learns the planted signal", auc > 0.75, f"AUC={auc:.3f}")

    # ---------------- fabricated R3 ----------------
    print("\n[R3 fabricated]")
    fabricate_r3(cfg, df, "codebert", quality=3.4, seed=13)
    fabricate_r3(cfg, df, "codebert", quality=3.4, seed=21)
    fabricate_r3(cfg, df, "distilroberta", quality=1.6, seed=13)
    fabricate_r3(cfg, df, "distilroberta", quality=1.6, seed=21)
    check("chunk artifacts written",
          os.path.exists(os.path.join(cfg.dir_runs, "smellycode__codebert__seed13",
                                      "chunk_prob_test.npy")))

    # ---------------- R4/R5/R6 ----------------
    print("\n[R4/R5/R6]")
    prose = rp.stage_r456(cfg)
    for name in ("table10_predictive", "table11_per_label",
                 "table12_aggregation", "table13_calibration"):
        p = os.path.join(cfg.dir_tables, f"{name}.tex")
        ok = os.path.exists(p) and os.path.getsize(p) > 40
        check(f"{name}.tex non-empty", ok)

    check("best encoder identified", prose.get("smellycode.best_encoder") == "codebert",
          str(prose.get("smellycode.best_encoder")))
    check("encoder beats baseline", prose.get("smellycode.encoder_minus_baseline", -1) > 0,
          str(prose.get("smellycode.encoder_minus_baseline")))
    check("threshold tuning helps",
          prose.get("smellycode.threshold_gain", -1) > 0,
          f"0.5={prose.get('smellycode.macro_f1_at_0.5')} tuned={prose.get('smellycode.macro_f1_tuned')}")
    check("multi-window elements present",
          prose.get("smellycode.n_multiwindow_test", 0) > 0,
          str(prose.get("smellycode.n_multiwindow_test")))
    check("aggregation spread computed",
          prose.get("smellycode.aggregation_spread_multiwindow") is not None)
    check("calibration reduces ECE", prose.get("smellycode.ece_improved") is True,
          f"{prose.get('smellycode.ece_before')} -> {prose.get('smellycode.ece_after')}")
    check("bootstrap CI recorded", "smellycode.macro_f1_ci" in prose,
          str(prose.get("smellycode.macro_f1_ci")))

    print(f"        macro-F1 0.5={prose.get('smellycode.macro_f1_at_0.5')} "
          f"tuned={prose.get('smellycode.macro_f1_tuned')} "
          f"gain={prose.get('smellycode.threshold_gain')}")
    print(f"        ECE {prose.get('smellycode.ece_before'):.4f} -> "
          f"{prose.get('smellycode.ece_after'):.4f} at T="
          f"{prose.get('smellycode.temperature_scalar'):.3f}")

    # ---------------- R9 ----------------
    print("\n[R9]")
    prose = rp.stage_r9(cfg, prose)
    check("statistics written", os.path.exists(os.path.join(cfg.dir_artifacts, "r9_statistics.json")))
    check("H1 verdict produced", "smellycode.H1_verdict" in prose,
          str(prose.get("smellycode.H1_verdict")))
    check("H1 supported for a genuinely better encoder",
          prose.get("smellycode.H1_verdict") == "supported",
          f"{prose.get('smellycode.H1_verdict')} p={prose.get('smellycode.H1_p_adj')}")
    check("H2 verdict produced", "smellycode.H2_verdict" in prose)
    check("H4 verdict produced", "smellycode.H4_verdict" in prose)

    # ---------------- tables ----------------
    print("\n[tables]")
    from cmes_pipeline.config import environment_record
    from cmes_pipeline import tables as tbl
    tbl.table8_run_config(cfg.to_dict(), environment_record(), cfg.dir_tables)
    tbl.prose_values(prose, cfg.dir_tables)
    check("Table 8 written", os.path.exists(os.path.join(cfg.dir_tables, "table8_run_config.tex")))
    check("prose values written", os.path.exists(os.path.join(cfg.dir_tables, "prose_values.md")))

    t10 = open(os.path.join(cfg.dir_tables, "table10_predictive.tex")).read()
    check("Table 10 has one row per model/dataset", t10.count("\\\\") == 4, str(t10.count("\\\\")))
    check("Table 10 reports mean +- sd", "$\\pm$" in t10)
    check("Table 10 has 10 columns", all(l.count("&") == 9 for l in t10.strip().split("\n")),
          str([l.count("&") for l in t10.strip().split("\n")]))

    t11 = open(os.path.join(cfg.dir_tables, "table11_per_label.tex")).read()
    check("Table 11 has one row per label", t11.count("\\\\") == 4, str(t11.count("\\\\")))
    check("Table 11 has 6 columns", all(l.count("&") == 5 for l in t11.strip().split("\n")))

    t12 = open(os.path.join(cfg.dir_tables, "table12_aggregation.tex")).read()
    check("Table 12 has four operators", t12.count("\\\\") == 4, str(t12.count("\\\\")))

    print("\n--- Table 10 preview ---")
    print(t10)
    print("--- Table 12 preview ---")
    print(t12)

    print("\n" + "=" * 68)
    print(f"passed {PASS}   failed {FAIL}")
    print("=" * 68)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
