#!/usr/bin/env python3
"""End-to-end driver for runs R1-R9.

Each stage is independently resumable: artifacts are written under
cfg.root and a stage that finds its output skips recomputation. A dropped
Colab session therefore costs at most one epoch.

    python run_pipeline.py --profile lean --stages all
    python run_pipeline.py --profile lean --stages r4,r5,r6,r9   # GPU-free rerun
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cmes_pipeline import baselines as bl
from cmes_pipeline import tables as tbl
from cmes_pipeline.config import ENCODERS, Config, environment_record
from cmes_pipeline.data import load_dataset, save_audit
from cmes_pipeline.fetch import fetch_all
from cmes_pipeline.metrics import (assert_micro_within_per_label, bootstrap_ci,
                                   multilabel_metrics, per_label_metrics)
from cmes_pipeline.postproc import (aggregate_chunks, calibration_report,
                                    select_tau, select_thresholds,
                                    threshold_ablation)
from cmes_pipeline.stats import (compare_explainers, compare_models,
                                 hypothesis_verdict)

STAGES = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r9"]


class Budget:
    """Hard wall-clock ceiling for a run.

    Estimating cost up front is unreliable: it depends on the GPU, the
    sequence length, how many elements spill into multiple windows, and what
    else is sharing the Colab host. So this measures instead. After each unit
    of work it records the elapsed time, and before starting the next one it
    asks whether the MEASURED mean would still fit. If not it stops cleanly
    and reports what remains, rather than overrunning by hours.

    Completed fits are checkpointed, so a budgeted run is not a truncated
    run -- it is a resumable one. Re-running the same command continues from
    where it stopped.
    """

    def __init__(self, hours: Optional[float]):
        self.limit = float(hours) * 3600.0 if hours else None
        self.t0 = time.time()
        self.durations: List[float] = []
        self.skipped: List[str] = []

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    @property
    def remaining(self) -> Optional[float]:
        return None if self.limit is None else self.limit - self.elapsed

    def record(self, seconds: float) -> None:
        self.durations.append(seconds)

    def can_afford(self, label: str, reserve: float = 0.0) -> bool:
        """True if the measured mean unit still fits in the remaining time.

        `reserve` holds back seconds for the stages that must still run after
        this one (R4-R6, R7, R9), so the guard does not spend the entire
        budget on training and leave nothing to produce tables with.
        """
        if self.limit is None:
            return True
        if not self.durations:
            return True          # never block the first unit; measure it
        need = float(np.mean(self.durations))
        if self.elapsed + need + reserve > self.limit:
            self.skipped.append(label)
            return False
        return True

    def report(self) -> None:
        m = self.elapsed / 60
        if self.limit is None:
            print(f"\n[budget] elapsed {m:.1f} min (no ceiling set)")
            return
        print(f"\n[budget] elapsed {m:.1f} min of {self.limit/60:.0f} min")
        if self.durations:
            print(f"[budget] {len(self.durations)} units, mean "
                  f"{np.mean(self.durations)/60:.1f} min each")
        if self.skipped:
            print(f"[budget] {len(self.skipped)} unit(s) deferred to stay inside "
                  f"the ceiling:")
            for s in self.skipped[:10]:
                print(f"           {s}")
            if len(self.skipped) > 10:
                print(f"           ... and {len(self.skipped)-10} more")
            print("[budget] Re-run the SAME command to continue; finished work "
                  "is skipped automatically.")


def _save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))


def _load(path: str):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return None


# --------------------------------------------------------------------------
def stage_r1(cfg: Config) -> Dict[str, pd.DataFrame]:
    print("\n===== R1: data audit and leakage check =====")
    frames, reports = {}, []
    for ds in cfg.datasets:
        df, rep = load_dataset(cfg, ds)
        if rep.cross_split_hash_overlap > 0:
            raise RuntimeError(
                f"{ds}: {rep.cross_split_hash_overlap} identical code hashes span "
                "partitions. Fix the split before training; this is leakage."
            )
        frames[ds] = df
        reports.append(rep)
        print(f"  {ds}: {rep.n_after_clean} elements, {rep.n_projects} projects, "
              f"splits={rep.split_counts}, cardinality={rep.label_cardinality:.3f}")
        df.to_parquet(os.path.join(cfg.dir_data, f"elements_{ds}.parquet"), index=False)
    save_audit(reports, os.path.join(cfg.dir_artifacts, "r1_audit.json"))
    tbl.table7_dataset_audit([r.to_dict() for r in reports], cfg.dir_tables)
    return frames


def _frames(cfg: Config) -> Dict[str, pd.DataFrame]:
    out = {}
    for ds in cfg.datasets:
        p = os.path.join(cfg.dir_data, f"elements_{ds}.parquet")
        if not os.path.exists(p):
            raise RuntimeError(f"run R1 first: missing {p}")
        out[ds] = pd.read_parquet(p)
    return out


def stage_r2(cfg: Config, frames: Dict[str, pd.DataFrame]) -> dict:
    print("\n===== R2: static-metric baselines =====")
    out: dict = {}
    for ds, df in frames.items():
        if not bl.metric_columns(df):
            print(f"  {ds}: no published metrics, skipping (baseline is SmellyCode++ only)")
            continue
        labels = cfg.labels_for(ds)
        res = bl.run_baselines(df, labels, cfg)
        for name, per_seed in res.items():
            for seed, payload in per_seed.items():
                d = os.path.join(cfg.dir_runs, f"{ds}__{name}__seed{seed}")
                os.makedirs(d, exist_ok=True)
                for k, v in payload.items():
                    np.save(os.path.join(d, f"{k}.npy"), v)
        out[ds] = list(res)
    _save(out, os.path.join(cfg.dir_artifacts, "r2_baselines.json"))
    return out


def stage_r3(cfg: Config, frames: Dict[str, pd.DataFrame],
             budget: Optional["Budget"] = None) -> None:
    print("\n===== R3: encoder benchmark =====")
    from cmes_pipeline.features import build_or_load, window_statistics
    from cmes_pipeline.models import predict_split, train_one

    total = len(frames) * len(cfg.encoders) * len(cfg.seeds)
    print(f"  planned: {total} fits "
          f"({len(frames)} datasets x {len(cfg.encoders)} encoders x "
          f"{len(cfg.seeds)} seeds)")
    if budget and budget.limit:
        print(f"  ceiling: {budget.limit/60:.0f} min total; the first fit is "
              f"measured and the rest are scheduled against it")

    # Hold time back for the stages that still have to run after R3, or the
    # guard will happily spend the whole budget on training and leave nothing
    # to produce tables with.
    reserve = 15 * 60 if ("r7" in cfg._active_stages) else 6 * 60

    done = 0
    for ds, df in frames.items():
        labels = cfg.labels_for(ds)
        for enc in cfg.encoders:
            ckpt = ENCODERS[enc]
            windows = build_or_load(df, labels, cfg, ds, ckpt)
            stats = {s: window_statistics(w) for s, w in windows.items()}
            _save(stats, os.path.join(cfg.dir_artifacts, f"windows_{ds}_{enc}.json"))
            for seed in cfg.seeds:
                tag = f"{ds}/{enc}/seed{seed}"
                rdir_probe = os.path.join(cfg.dir_runs, f"{ds}__{enc}__seed{seed}")
                already = os.path.exists(os.path.join(rdir_probe, "train_result.json"))
                if not already and budget and not budget.can_afford(tag, reserve):
                    continue
                t_fit = time.time()
                res, rdir = train_one(cfg, ds, enc, seed, windows, labels)
                for split in ("val", "test"):
                    predict_split(cfg, rdir, enc, windows[split], len(labels), split)
                if not already and budget:
                    budget.record(time.time() - t_fit)
                done += 1
                elapsed = f", {budget.elapsed/60:.0f} min elapsed" if budget else ""
                print(f"  done {res.run_id}: val macro-F1 {res.best_val_macro_f1:.4f} "
                      f"({res.train_seconds:.0f}s, {res.peak_vram_gb:.2f} GB) "
                      f"[{done}/{total}{elapsed}]")


def _chunk_artifacts(cfg: Config, ds: str, model: str, seed: int):
    d = os.path.join(cfg.dir_runs, f"{ds}__{model}__seed{seed}")
    if model in bl.BASELINES:
        return {
            "prob_val": np.load(os.path.join(d, "prob_val.npy")),
            "prob_test": np.load(os.path.join(d, "prob_test.npy")),
            "y_val": np.load(os.path.join(d, "y_val.npy")),
            "y_test": np.load(os.path.join(d, "y_test.npy")),
            "is_chunked": False,
        }
    return {
        "chunk_val": np.load(os.path.join(d, "chunk_prob_val.npy")),
        "chunk_test": np.load(os.path.join(d, "chunk_prob_test.npy")),
        "eidx_val": np.load(os.path.join(d, "element_index_val.npy")),
        "eidx_test": np.load(os.path.join(d, "element_index_test.npy")),
        "y_val": np.load(os.path.join(d, "labels_val.npy")),
        "y_test": np.load(os.path.join(d, "labels_test.npy")),
        "is_chunked": True,
    }


def _element_probs(art, operator: str, tau: float):
    if not art["is_chunked"]:
        return art["prob_val"], art["prob_test"], None
    pv, _ = aggregate_chunks(art["chunk_val"], art["eidx_val"], operator, tau)
    pt, counts = aggregate_chunks(art["chunk_test"], art["eidx_test"], operator, tau)
    return pv, pt, counts


def stage_r456(cfg: Config) -> dict:
    """R4 aggregation, R5 thresholds, R6 calibration. GPU-free."""
    print("\n===== R4/R5/R6: aggregation, thresholds, calibration =====")
    predictive: List[dict] = []
    per_label_rows: List[dict] = []
    agg_rows: List[dict] = []
    calib_rows: List[dict] = []
    prose: dict = {}

    for ds in cfg.datasets:
        labels = cfg.labels_for(ds)
        models = list(cfg.encoders)
        if os.path.exists(os.path.join(cfg.dir_runs, f"{ds}__logistic_regression__seed{cfg.seeds[0]}")):
            models = list(bl.BASELINES) + models

        best_model, best_score = None, -np.inf
        for model in models:
            per_seed, vram = [], []
            for seed in cfg.seeds:
                try:
                    art = _chunk_artifacts(cfg, ds, model, seed)
                except FileNotFoundError:
                    continue
                tau = 0.25
                if art["is_chunked"]:
                    tau, _ = select_tau(
                        art["chunk_val"], art["eidx_val"], art["y_val"], cfg.softmax_tau_grid
                    )
                pv, pt, _ = _element_probs(art, "max", tau)
                thr = select_thresholds(art["y_val"], pv, cfg.threshold_grid_steps,
                                        cfg.threshold_objective)
                m = multilabel_metrics(art["y_test"], pt, thr)
                pl = per_label_metrics(art["y_test"], pt, thr, labels)
                assert_micro_within_per_label(m, pl)
                per_seed.append(m)
                rd = os.path.join(cfg.dir_runs, f"{ds}__{model}__seed{seed}")
                tr = _load(os.path.join(rd, "train_result.json"))
                if tr:
                    vram.append(tr.get("peak_vram_gb", 0.0))
                np.save(os.path.join(rd, "thresholds.npy"), thr)
            if not per_seed:
                continue
            predictive.append(
                {"dataset": ds, "model": model, "per_seed": per_seed,
                 "peak_vram_gb": float(np.mean(vram)) if vram else None}
            )
            macro = float(np.mean([s["f1_macro"] for s in per_seed]))
            if macro > best_score and model not in bl.BASELINES:
                best_model, best_score = model, macro

        if best_model is None:
            continue
        prose[f"{ds}.best_encoder"] = best_model
        prose[f"{ds}.best_encoder_macro_f1"] = round(best_score, 4)
        base_rows = [r for r in predictive if r["dataset"] == ds and r["model"] in bl.BASELINES]
        if base_rows:
            bb = max(base_rows, key=lambda r: np.mean([s["f1_macro"] for s in r["per_seed"]]))
            bscore = float(np.mean([s["f1_macro"] for s in bb["per_seed"]]))
            prose[f"{ds}.best_baseline"] = bb["model"]
            prose[f"{ds}.best_baseline_macro_f1"] = round(bscore, 4)
            prose[f"{ds}.encoder_minus_baseline"] = round(best_score - bscore, 4)

        seed0 = cfg.seeds[0]
        art = _chunk_artifacts(cfg, ds, best_model, seed0)

        # ---- R4 aggregation ----
        if art["is_chunked"]:
            tau, _ = select_tau(art["chunk_val"], art["eidx_val"], art["y_val"], cfg.softmax_tau_grid)
            prose[f"{ds}.softmax_tau"] = tau
            # Scoped to THIS dataset only. `agg_rows` (the module-level
            # accumulator feeding the final table) is shared across every
            # dataset in cfg.datasets, so reading spread/best-operator back
            # out of it here would mix this dataset's rows with whatever a
            # PRIOR dataset already appended -- e.g. on the default two-dataset
            # run, DACOS's numbers would silently include SmellyCode++'s.
            ds_agg_rows: List[dict] = []
            for op in cfg.aggregators:
                pv, pt, counts = _element_probs(art, op, tau)
                thr = select_thresholds(art["y_val"], pv, cfg.threshold_grid_steps)
                m = multilabel_metrics(art["y_test"], pt, thr)
                multi = counts > 1
                m_multi = (multilabel_metrics(art["y_test"][multi], pt[multi], thr)["f1_macro"]
                           if multi.sum() > 0 else float("nan"))
                ds_agg_rows.append({"dataset": ds, "operator": op, **m,
                                    "f1_macro_multiwindow": m_multi,
                                    "tau": tau if op == "softmax" else None,
                                    "n_multiwindow": int(multi.sum())})
            agg_rows.extend(ds_agg_rows)
            prose[f"{ds}.n_multiwindow_test"] = int((counts > 1).sum())
            prose[f"{ds}.pct_multiwindow_test"] = round(float((counts > 1).mean() * 100), 2)
            spread = [r["f1_macro"] for r in ds_agg_rows]
            prose[f"{ds}.aggregation_spread_macro_f1"] = round(max(spread) - min(spread), 4)
            ms = [r["f1_macro_multiwindow"] for r in ds_agg_rows if not np.isnan(r["f1_macro_multiwindow"])]
            if ms:
                prose[f"{ds}.aggregation_spread_multiwindow"] = round(max(ms) - min(ms), 4)
                prose[f"{ds}.best_aggregator"] = ds_agg_rows[int(np.nanargmax(
                    [r["f1_macro_multiwindow"] for r in ds_agg_rows]))]["operator"]

        # ---- R5 thresholds ----
        pv, pt, _ = _element_probs(art, "max", prose.get(f"{ds}.softmax_tau", 0.25))
        thr = select_thresholds(art["y_val"], pv, cfg.threshold_grid_steps)
        ab = threshold_ablation(art["y_test"], pt, thr)
        prose[f"{ds}.macro_f1_at_0.5"] = round(ab["default_0.5"]["f1_macro"], 4)
        prose[f"{ds}.macro_f1_tuned"] = round(ab["validation_tuned"]["f1_macro"], 4)
        prose[f"{ds}.threshold_gain"] = round(
            ab["validation_tuned"]["f1_macro"] - ab["default_0.5"]["f1_macro"], 4)

        pl = per_label_metrics(art["y_test"], pt, thr, labels)
        for r in pl:
            per_label_rows.append({"dataset": ds, **r})
        worst = min(pl, key=lambda r: r["f1"])
        prose[f"{ds}.worst_label"] = worst["label"]
        prose[f"{ds}.worst_label_f1"] = round(worst["f1"], 4)
        prose[f"{ds}.worst_label_support"] = worst["support"]

        point, lo, hi = bootstrap_ci(art["y_test"], pt, thr, "f1_macro",
                                     cfg.bootstrap_n, cfg.ci_level, seed=cfg.split_seed)
        prose[f"{ds}.macro_f1_ci"] = f"[{lo:.4f}, {hi:.4f}]"

        # ---- R6 calibration ----
        rep = calibration_report(art["y_val"], pv, art["y_test"], pt,
                                 cfg.ece_bins, cfg.calibration_label_wise, cfg.prob_clip)
        calib_rows.append({"dataset": ds, "model": best_model, **rep})
        for k in ("ece_before", "ece_after", "brier_before", "brier_after",
                  "temperature_scalar", "ece_improved"):
            prose[f"{ds}.{k}"] = rep[k]

    tbl.table10_predictive(predictive, cfg.dir_tables)
    tbl.table11_per_label(per_label_rows, cfg.dir_tables)
    if agg_rows:
        tbl.table12_aggregation(agg_rows, cfg.dir_tables)
    tbl.table13_calibration(calib_rows, cfg.dir_tables)
    _save({"predictive": predictive, "per_label": per_label_rows,
           "aggregation": agg_rows, "calibration": calib_rows},
          os.path.join(cfg.dir_artifacts, "r456_results.json"))
    return prose


def select_explain_target(cfg: Config, prose: dict):
    """Pick the single (dataset, encoder) pair R7 explains.

    The manuscript frames R7 as running on "the best validated encoder"
    (Table 9), singular -- one explainer benchmark, not one per dataset,
    because SHAP and LIME are by far the most expensive stage. That makes the
    choice of WHICH dataset load-bearing: it must be the pair with the best
    predictive macro-F1 across every dataset actually run, not whichever
    happens to sit first in cfg.datasets. Defaulting to position [0] would
    describe SmellyCode++ in Table 14 even on a run where DACOS's encoder was
    the stronger model, contradicting the manuscript's own wording.

    Returns (dataset, encoder, macro_f1, others) where `others` lists the
    (dataset, macro_f1) pairs that were not selected.
    """
    candidates = [
        (d, float(prose[f"{d}.best_encoder_macro_f1"]), prose[f"{d}.best_encoder"])
        for d in cfg.datasets
        if f"{d}.best_encoder" in prose and f"{d}.best_encoder_macro_f1" in prose
    ]
    if not candidates:
        raise RuntimeError(
            "R7 needs a best_encoder from R4/R5/R6 for at least one dataset. "
            "Run --stages r4,r5,r6 before r7."
        )
    ds, best_f1, best = max(candidates, key=lambda t: t[1])
    others = [(d, f1) for d, f1, _ in candidates if d != ds]
    return ds, best, best_f1, others


def stage_r7(cfg: Config, frames: Dict[str, pd.DataFrame], prose: dict) -> dict:
    print("\n===== R7: explainer benchmark =====")
    import torch

    from cmes_pipeline.explain import (ScoredModel, run_explainer_benchmark,
                                       select_explanation_subset)
    from cmes_pipeline.features import build_or_load
    from cmes_pipeline.models import MultiLabelEncoder
    from transformers import AutoTokenizer

    ds, best, best_f1, others = select_explain_target(cfg, prose)
    if others:
        alt = others[0][0]
        print(f"[explain] R7 runs once, on the best (dataset, encoder) pair across "
              f"all datasets run, because SHAP and LIME are the most expensive "
              f"stage. Selected: {ds}/{best} (macro-F1={best_f1:.4f}). "
              f"Not selected: {', '.join(f'{d}={f:.4f}' for d, f in others)}. "
              f"For explanations on {alt} as well, rerun with "
              f"--datasets {alt} --stages r7 --root <a separate root>.")
    prose["explain.dataset"] = ds
    prose["explain.encoder"] = best
    labels = cfg.labels_for(ds)
    ckpt = ENCODERS[best]
    rdir = os.path.join(cfg.dir_runs, f"{ds}__{best}__seed{cfg.seeds[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiLabelEncoder(ckpt, len(labels)).to(device)
    from cmes_pipeline.models import _torch_load
    model.load_state_dict(_torch_load(os.path.join(rdir, "best.pt"), device))
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=True)
    sm = ScoredModel(model, tok, device, cfg.explain_max_tokens, cfg.fp16)

    df = frames[ds]
    windows = build_or_load(df, labels, cfg, ds, ckpt, splits=("test",))
    ws = windows["test"]
    codes = df[df["split"] == "test"].reset_index(drop=True)["code"].tolist()

    art = _chunk_artifacts(cfg, ds, best, cfg.seeds[0])
    pt, _ = aggregate_chunks(art["chunk_test"], art["eidx_test"], "max")
    subset = select_explanation_subset(labels, art["y_test"], pt,
                                       cfg.explain_subset_n, cfg.explain_seed)
    print(f"  explaining {len(subset)} (element, label) pairs with {best}")
    out = run_explainer_benchmark(sm, codes, subset, cfg)
    tbl.table14_faithfulness(out["summary"], cfg.dir_tables)
    _save(out, os.path.join(cfg.dir_artifacts, "r7_explainers.json"))

    ok = [s for s in out["summary"] if not np.isnan(s["deletion_auc"])]
    if ok:
        prose["explain.lowest_deletion_auc"] = min(ok, key=lambda s: s["deletion_auc"])["explainer"]
        prose["explain.highest_insertion_auc"] = max(ok, key=lambda s: s["insertion_auc"])["explainer"]
        times = [s["seconds_per_sample"] for s in ok if s["seconds_per_sample"] > 0]
        if times:
            prose["explain.cost_orders_of_magnitude"] = round(
                float(np.log10(max(times) / min(times))), 2)
            prose["explain.max_seconds_per_sample"] = round(max(times), 2)
    return prose


def stage_r9(cfg: Config, prose: dict) -> dict:
    print("\n===== R9: paired statistical analysis =====")
    results = _load(os.path.join(cfg.dir_artifacts, "r456_results.json")) or {}
    out: dict = {}

    for ds in cfg.datasets:
        labels = cfg.labels_for(ds)
        preds = {}
        for model in list(bl.BASELINES) + list(cfg.encoders):
            try:
                art = _chunk_artifacts(cfg, ds, model, cfg.seeds[0])
            except FileNotFoundError:
                continue
            pv, pt, _ = _element_probs(art, "max", 0.25)
            thr = select_thresholds(art["y_val"], pv, cfg.threshold_grid_steps)
            preds[model] = (pt, thr)
            y = art["y_test"]
        if len(preds) < 2:
            continue
        rows = compare_models(y, preds, "f1_macro", cfg.bootstrap_n,
                              seed=cfg.split_seed, correction=cfg.multiplicity)
        out[f"{ds}_models"] = rows
        best = prose.get(f"{ds}.best_encoder")
        for r in rows:
            if best and r["model_a"] == best and r["model_b"] in bl.BASELINES:
                prose[f"{ds}.H1_p_adj"] = r["p_bootstrap_adj"]
                prose[f"{ds}.H1_verdict"] = hypothesis_verdict(
                    r["p_bootstrap_adj"], r["difference"])
                prose[f"{ds}.H1_ci"] = f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"

    ex = _load(os.path.join(cfg.dir_artifacts, "r7_explainers.json"))
    if ex:
        scores = {}
        for method, rows in ex["per_sample"].items():
            vals = [r["deletion_auc"] for r in rows if not np.isnan(r["deletion_auc"])]
            if vals:
                scores[method] = vals
        common = min((len(v) for v in scores.values()), default=0)
        if common >= 3 and len(scores) >= 2:
            scores = {k: v[:common] for k, v in scores.items()}
            rows = compare_explainers(scores, higher_is_better=False,
                                      correction=cfg.multiplicity)
            out["explainers"] = rows
            best_p = min(r["p_wilcoxon_adj"] for r in rows)
            prose["H3_min_p_adj"] = best_p
            prose["H3_verdict"] = "supported" if best_p < 0.05 else "not supported"

    for ds in cfg.datasets:
        gain = prose.get(f"{ds}.aggregation_spread_multiwindow")
        if gain is not None:
            prose[f"{ds}.H2_verdict"] = "supported" if gain > 0.005 else "not supported"
        ei = prose.get(f"{ds}.ece_improved")
        if ei is not None:
            prose[f"{ds}.H4_verdict"] = "supported" if ei else "not supported"

    _save(out, os.path.join(cfg.dir_artifacts, "r9_statistics.json"))
    return prose


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="lean",
                    choices=["smoke", "deadline", "fast", "lean", "full"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--stages", default="all")
    ap.add_argument("--smellycode-csv", default="")
    ap.add_argument("--dacos-sql", default="", help="DACOSMain.sql (variant=main)")
    ap.add_argument("--dacos-extended-sql", default="", help="DACOSExtended.sql (DACOSX)")
    ap.add_argument("--dacos-files-zip", default="", help="files.zip holding the Java source")
    ap.add_argument("--dacos-variant", default="", choices=["", "main", "extended"])
    ap.add_argument("--dacos-csv", default="")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--config", default=None)
    ap.add_argument("--budget-hours", type=float, default=None,
                    help="hard wall-clock ceiling; work is deferred, not "
                         "truncated -- re-run to continue")
    ap.add_argument("--no-fetch", action="store_true",
                    help="skip R0; use only the paths given explicitly")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config(profile=args.profile)
    if args.root:
        cfg.root = args.root
    if args.smellycode_csv:
        cfg.smellycode_csv = args.smellycode_csv
    if args.dacos_sql:
        cfg.dacos_main_sql = args.dacos_sql
        cfg.dacos_variant = "main"
    if args.dacos_extended_sql:
        cfg.dacos_extended_sql = args.dacos_extended_sql
    if args.dacos_files_zip:
        cfg.dacos_files_zip = args.dacos_files_zip
    if args.dacos_variant:
        cfg.dacos_variant = args.dacos_variant
    if args.dacos_csv:
        cfg.dacos_csv = args.dacos_csv
    if args.datasets:
        cfg.datasets = args.datasets.split(",")
    if args.budget_hours is not None:
        cfg.budget_hours = args.budget_hours
    cfg.ensure_dirs()
    cfg.save(os.path.join(cfg.dir_artifacts, "config.json"))

    from cmes_pipeline import version_banner, selftest_paths
    print("\n" + "=" * 70)
    print(version_banner())
    print("=" * 70)
    if not selftest_paths():
        raise RuntimeError(
            "STALE CODE: the unpacked package is missing at least one fix this\n"
            "driver depends on. Running anyway would produce DACOS numbers that\n"
            "look plausible and are wrong.\n"
            "  1. confirm the zip on Drive is the newest download\n"
            "  2. rm -rf /content/pipe && mkdir -p /content/pipe\n"
            "  3. cd /content/pipe && unzip -o -q <zip>\n"
            "  4. restart the Colab runtime (Runtime > Restart session)"
        )

    env = environment_record()
    _save(env, os.path.join(cfg.dir_artifacts, "environment.json"))
    print(json.dumps(env, indent=2))

    stages = STAGES if args.stages == "all" else args.stages.lower().split(",")
    cfg._active_stages = stages
    budget = Budget(cfg.budget_hours)
    if budget.limit:
        print(f"\n[budget] ceiling {budget.limit/60:.0f} min. Work that will "
              f"not fit is deferred and checkpointed; re-run the same command "
              f"to continue.")

    # R0 runs whenever anything downstream needs data, unless suppressed.  This
    # is what makes the pipeline self-contained: no manual downloads.
    needs_data = any(st in stages for st in ("r0", "r1", "r2", "r3", "r7"))
    if needs_data and not args.no_fetch:
        fetch_all(cfg)
        cfg.save(os.path.join(cfg.dir_artifacts, "config.json"))
    if stages == ["r0"]:
        print("\nDatasets ready.")
        return 0
    prose_path = os.path.join(cfg.dir_artifacts, "prose_partial.json")
    prose = _load(prose_path) or {}

    frames: Optional[Dict[str, pd.DataFrame]] = None
    if "r1" in stages:
        frames = stage_r1(cfg)
    if any(s in stages for s in ("r2", "r3", "r7")):
        frames = frames or _frames(cfg)
    if "r2" in stages:
        stage_r2(cfg, frames)
    if "r3" in stages:
        stage_r3(cfg, frames, budget)
    if any(s in stages for s in ("r4", "r5", "r6")):
        prose.update(stage_r456(cfg))
        _save(prose, prose_path)
    if "r7" in stages:
        prose.update(stage_r7(cfg, frames, prose))
        _save(prose, prose_path)
    if "r9" in stages:
        prose.update(stage_r9(cfg, prose))
        _save(prose, prose_path)

    tbl.table8_run_config(cfg.to_dict(), env, cfg.dir_tables)
    tbl.prose_values(prose, cfg.dir_tables)
    budget.report()
    if budget.skipped:
        print("\nStages ran, but some fits were deferred to respect the "
              "ceiling. The tables written are based on the fits that "
              "completed. Re-run to fill in the rest.")
    else:
        print("\nAll requested stages complete.")
    print(f"LaTeX table bodies: {cfg.dir_tables}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
