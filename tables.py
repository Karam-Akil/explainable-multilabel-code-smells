"""ReportGenerator: emit LaTeX table bodies that drop straight into the manuscript.

Each function writes the *rows only*, matching the column order of the
corresponding manuscript table, so you replace the body between \\midrule and
\\bottomrule and leave the surrounding table environment untouched.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

ENCODER_DISPLAY = {
    "codebert": "CodeBERT",
    "graphcodebert": "GraphCodeBERT",
    "deberta-v3-base": "DeBERTa-v3-base",
    "roberta-base": "RoBERTa-base",
    "distilroberta": "DistilRoBERTa",
    "logistic_regression": "Logistic regression (14 metrics)",
    "random_forest": "Random Forest (14 metrics)",
}
DATASET_DISPLAY = {"smellycode": "SmellyCode++", "dacos": "DACOS/\\allowbreak{}DACOSX"}
EXPLAINER_DISPLAY = {
    "integrated_gradients": "Integrated Gradients",
    "expected_gradients": "Expected Gradients",
    "deepshap": "DeepSHAP",
    "shap": "SHAP",
    "lime": "LIME",
    "cem": "CEM PP/PN",
    "counterfactual_deletion": "Counterfactual deletion",
}
AGG_DISPLAY = {"max": "Max", "mean": "Mean", "noisy_or": "Noisy-OR", "softmax": "Softmax-weighted"}


def _f(x, d: int = 3) -> str:
    if x is None:
        return "--"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if np.isnan(v):
        return "--"
    return f"{v:.{d}f}"


def _ms(values: Sequence[float], d: int = 3) -> str:
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return "--"
    if arr.size == 1:
        return f"{arr[0]:.{d}f}"
    return f"{arr.mean():.{d}f} $\\pm$ {arr.std(ddof=1):.{d}f}"


def _write(path: str, body: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body.rstrip() + "\n")
    print(f"[tables] wrote {path}")
    return path


# --------------------------------------------------------------------------
def table7_dataset_audit(reports: List[dict], out_dir: str) -> str:
    """Manuscript Table 7: dataset audit.

    Reports the duplicate merge explicitly. Identical code is common in both
    corpora, and collapsing it changes the label counts, so the pre/post
    figures belong in the paper rather than in a log file a reviewer never
    sees.
    """
    lines = []
    for r in reports:
        name = DATASET_DISPLAY.get(r["dataset"], r["dataset"])
        sc, sp = r["split_counts"], r["split_projects"]
        prev = r.get("label_prevalence", {})
        defined = r.get("label_defined", {})
        before = r.get("label_positives_before_dedup", {})
        after = r.get("label_positives_after_dedup", {})

        parts = []
        for lab in prev:
            nd = sum(defined.get(s, {}).get(lab, 0) for s in ("train", "val", "test"))
            pos = sum(r["label_positives"].get(s, {}).get(lab, 0)
                      for s in ("train", "val", "test"))
            parts.append(f"{lab}: {pos:,}/{nd:,} ({prev[lab]:.4f})")
        pos_str = "; ".join(parts)

        dedup = ""
        if before and after:
            tb, ta = sum(before.values()), sum(after.values())
            dedup = (f" Duplicates merged: {r['n_dropped_duplicate']:,} of "
                     f"{r['n_raw']:,}; label positives {tb:,} $\\rightarrow$ {ta:,}.")

        lines.append(
            f"{name} & Java, method/class & "
            + ", ".join(prev.keys())
            + f" & Train: {sc['train']:,} ({sp['train']} proj.); "
            f"validation: {sc['val']:,} ({sp['val']}); test: {sc['test']:,} ({sp['test']}) & "
            f"Positives/defined: {pos_str}; mean labels/element: "
            f"{r['label_cardinality']:.3f}; density: {r['label_density']:.3f}."
            + dedup + " \\\\"
        )
    return _write(os.path.join(out_dir, "table7_dataset_audit.tex"), "\n".join(lines))


def table8_run_config(cfg_dict: dict, env: dict, out_dir: str) -> str:
    """Manuscript Table 8: run configuration."""
    seeds = ", ".join(str(s) for s in cfg_dict["seeds"])
    hw = f"{env.get('gpu', 'cpu')}, {env.get('platform', '')[:40]}"
    sw = (f"Python {env.get('python')}, PyTorch {env.get('torch')}, "
          f"CUDA {env.get('cuda')}, Transformers {env.get('transformers')}")
    rows = [
        ("Dataset/\\allowbreak{}version/\\allowbreak{}hash", "see split manifest",
         "Model checkpoint/\\allowbreak{}revision", "see run manifest"),
        ("Project split seed", str(cfg_dict["split_seed"]), "Training seeds", seeds),
        ("Max tokens/stride", f"{cfg_dict['max_length']} / {cfg_dict['stride']}",
         "Batch size/grad. accumulation", f"{cfg_dict['batch_size']} / {cfg_dict['grad_accum']}"),
        ("Epochs/early stopping", f"{cfg_dict['epochs']} / patience {cfg_dict['early_stopping_patience']}",
         "Learning rate/scheduler", f"{cfg_dict['lr']} / linear, warm-up {cfg_dict['warmup_ratio']}"),
        ("Weight decay/warm-up", f"{cfg_dict['weight_decay']} / {cfg_dict['warmup_ratio']}",
         "Loss and class weights", f"BCE with logits, capped pos\\_weight ($\\le${cfg_dict['pos_weight_cap']})"),
        ("Optimiser", "AdamW", "Mixed precision", "FP16" if cfg_dict["fp16"] else "FP32"),
        ("Aggregation operator", "max/mean/noisy-OR/softmax", "Softmax aggregation $\\tau$", "selected on validation"),
        ("Threshold objective", f"per-label {cfg_dict['threshold_objective']} on validation",
         "Per-label thresholds", "see thresholds.json"),
        ("Supervision", cfg_dict["supervision"] + "-level", "Explanation budget",
         f"Q={cfg_dict['perturbation_steps']}, IG steps={cfg_dict['ig_steps']}"),
        ("Hardware/software", hw, "Runtime/memory logging", sw),
    ]
    body = "\n".join(f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows)
    return _write(os.path.join(out_dir, "table8_run_config.tex"), body)


def table10_predictive(records: List[dict], out_dir: str) -> str:
    """Manuscript Table 10: same-protocol test performance.

    `records` entries: dataset, model, and one dict of metrics per seed.
    """
    cols = ["f1_micro", "f1_macro", "f1_weighted", "hamming_loss",
            "subset_accuracy", "pr_auc_macro", "roc_auc_macro"]
    lines = []
    for rec in records:
        ds = DATASET_DISPLAY.get(rec["dataset"], rec["dataset"])
        model = ENCODER_DISPLAY.get(rec["model"], rec["model"])
        cells = [_ms([s[c] for s in rec["per_seed"]]) for c in cols]
        vram = _f(rec.get("peak_vram_gb"), 2)
        lines.append(f"{ds} & {model} & " + " & ".join(cells) + f" & {vram} \\\\")
    return _write(os.path.join(out_dir, "table10_predictive.tex"), "\n".join(lines))


def table11_per_label(rows: List[dict], out_dir: str) -> str:
    """Manuscript Table 11: per-label results."""
    lines = []
    for r in rows:
        ds = "SmellyCode++" if r["dataset"] == "smellycode" else "DACOSX"
        lines.append(
            f"{ds} / {r['label']} & {_f(r['precision'])} & {_f(r['recall'])} & "
            f"{_f(r['f1'])} & {int(r['support'])} & {_f(r['threshold'])} \\\\"
        )
    return _write(os.path.join(out_dir, "table11_per_label.tex"), "\n".join(lines))


def table12_aggregation(rows: List[dict], out_dir: str) -> str:
    """Manuscript Table 12: aggregation ablation.

    `rows` may span more than one dataset (the driver runs R4 once per dataset
    in cfg.datasets). Each row carries its own "dataset" key, so this groups by
    dataset and inserts a labelled sub-heading rather than interleaving both
    datasets' operators under one anonymous "Max/Mean/..." block -- with two
    datasets both offering identical operator names, an unlabelled table would
    look complete while being unreadable.
    """
    order: List[str] = []
    by_ds: Dict[str, List[dict]] = {}
    for r in rows:
        ds = r.get("dataset", "unknown")
        if ds not in by_ds:
            by_ds[ds] = []
            order.append(ds)
        by_ds[ds].append(r)

    lines = []
    for ds in order:
        if len(order) > 1:
            name = DATASET_DISPLAY.get(ds, ds)
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{name}}}}} \\\\")
        for r in by_ds[ds]:
            tau = _f(r.get("tau"), 2) if r["operator"] == "softmax" else "--"
            lines.append(
                f"{AGG_DISPLAY.get(r['operator'], r['operator'])} & {_f(r['f1_micro'])} & "
                f"{_f(r['f1_macro'])} & {_f(r['hamming_loss'])} & {_f(r['pr_auc_macro'])} & "
                f"{_f(r['f1_macro_multiwindow'])} & {tau} \\\\"
            )
    return _write(os.path.join(out_dir, "table12_aggregation.tex"), "\n".join(lines))


def table13_calibration(rows: List[dict], out_dir: str) -> str:
    """Manuscript Table 13: calibration."""
    lines = []
    for r in rows:
        name = ("SmellyCode++ (" + ENCODER_DISPLAY.get(r["model"], r["model"]) + ")"
                if r["dataset"] == "smellycode"
                else "DACOS/DACOSX (" + ENCODER_DISPLAY.get(r["model"], r["model"]) + ")")
        lines.append(
            f"{name} & {_f(r['brier_before'], 4)} & {_f(r['brier_after'], 4)} & "
            f"{_f(r['ece_before'], 4)} & {_f(r['ece_after'], 4)} & "
            f"{_f(r['temperature_scalar'], 2)} \\\\"
        )
    return _write(os.path.join(out_dir, "table13_calibration.tex"), "\n".join(lines))


def table14_faithfulness(summary: List[dict], out_dir: str) -> str:
    """Manuscript Table 14: explanation faithfulness and cost."""
    lines = []
    for r in summary:
        name = EXPLAINER_DISPLAY.get(r["explainer"], r["explainer"])
        d = f"{_f(r['deletion_auc'])} $\\pm$ {_f(r.get('deletion_auc_sd', 0))}"
        i = f"{_f(r['insertion_auc'])} $\\pm$ {_f(r.get('insertion_auc_sd', 0))}"
        lines.append(
            f"{name} & {d} & {i} & {_f(r['selectivity'])} & {_f(r['stability'])} & "
            f"{_f(r['seconds_per_sample'], 2)} & {_f(r['peak_vram_gb'], 2)} \\\\"
        )
    return _write(os.path.join(out_dir, "table14_faithfulness.tex"), "\n".join(lines))


def prose_values(payload: dict, out_dir: str) -> str:
    """Every number the Results/Discussion/Conclusions prose needs, in one file,
    so the remaining [TBD] markers can be filled without re-deriving anything."""
    path = os.path.join(out_dir, "prose_values.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"[tables] wrote {path}")

    md = ["# Values for the manuscript prose", ""]
    def walk(node, prefix=""):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{prefix}{k}.")
        elif isinstance(node, (int, float, str, bool)) or node is None:
            md.append(f"- `{prefix.rstrip('.')}` = {node}")
    walk(payload)
    md_path = os.path.join(out_dir, "prose_values.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"[tables] wrote {md_path}")
    return path
