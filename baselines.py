"""R2: static-metric baselines.

Logistic regression and random forest on the 14 published SmellyCode++ metrics,
under the identical project-wise split used by the encoders. These are the
comparators for H1, so any difference in preprocessing between here and R3
would invalidate the hypothesis test.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config

BASELINES = ("logistic_regression", "random_forest")


def metric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("metric::")]


def _make(name: str, seed: int):
    if name == "logistic_regression":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(name)


def fit_predict_baseline(
    df: pd.DataFrame,
    labels: Sequence[str],
    name: str,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Binary-relevance: one independent classifier per label.

    Returns validation and test probability matrices aligned with the element
    order of each split, so they can be fed to the same threshold selection and
    calibration code as the encoder outputs.
    """
    cols = metric_columns(df)
    if not cols:
        raise RuntimeError(
            "no metric:: columns present. The static-metric baseline is only "
            "defined for SmellyCode++, which publishes 14 numerical metrics."
        )
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    Xtr = parts["train"][cols].to_numpy(dtype=np.float64)

    out: Dict[str, np.ndarray] = {}
    for split in ("val", "test"):
        out[f"prob_{split}"] = np.zeros((len(parts[split]), len(labels)))
        out[f"y_{split}"] = parts[split][list(labels)].to_numpy(dtype=np.int8)

    for c, lab in enumerate(labels):
        ytr = parts["train"][lab].to_numpy(dtype=np.int8)
        if ytr.sum() == 0 or ytr.sum() == len(ytr):
            # degenerate label in this split: emit the prior, do not crash
            prior = float(ytr.mean())
            for split in ("val", "test"):
                out[f"prob_{split}"][:, c] = prior
            continue
        model = _make(name, seed)
        model.fit(Xtr, ytr)
        for split in ("val", "test"):
            X = parts[split][cols].to_numpy(dtype=np.float64)
            out[f"prob_{split}"][:, c] = model.predict_proba(X)[:, 1]
    return out


def run_baselines(
    df: pd.DataFrame, labels: Sequence[str], cfg: Config
) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    results: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for name in BASELINES:
        results[name] = {}
        for seed in cfg.seeds:
            print(f"[baseline] {name} seed={seed}")
            results[name][seed] = fit_predict_baseline(df, labels, name, seed)
    return results
