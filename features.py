"""Chunker + TokenizerManager: overlapping token windows (manuscript Eqs. 1-3).

Windows are materialised once per (dataset, checkpoint, max_length, stride) and
cached to disk, because re-tokenising 100k elements on every Colab reconnect is
the single largest avoidable cost in the pipeline.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config


@dataclass
class WindowedSplit:
    """Flattened windows for one partition.

    `labels` is float32, NOT int8. DACOS leaves a label undefined (NaN) when it
    does not apply at an element's granularity -- e.g. a class-level element has
    no Long Parameter List verdict. int8 cannot represent NaN: casting to it
    silently turns every undefined cell into a hard negative, which reintroduces
    exactly the "undefined scored as true negative" error the granularity mask
    exists to prevent. Every consumer of `labels` (loss, metrics, thresholds,
    calibration) must treat NaN as "exclude this cell", never as 0.
    """
    input_ids: np.ndarray        # (n_chunks, L) int32
    attention_mask: np.ndarray   # (n_chunks, L) int8
    element_index: np.ndarray    # (n_chunks,) int32 -> row in `elements`
    labels: np.ndarray           # (n_elements, C) float32, NaN = undefined
    elements: pd.DataFrame       # one row per source element, order matches labels

    @property
    def n_chunks(self) -> int:
        return len(self.input_ids)

    @property
    def n_elements(self) -> int:
        return len(self.labels)

    def chunk_labels(self) -> np.ndarray:
        """Chunk-level supervision: each window inherits its element's labels."""
        return self.labels[self.element_index]

    def window_counts(self) -> np.ndarray:
        return np.bincount(self.element_index, minlength=self.n_elements)


def window_bounds(n_tokens: int, max_source: int, stride: int) -> List[Tuple[int, int]]:
    """Manuscript Eqs. 1-2. Returns inclusive-exclusive python slices."""
    if n_tokens <= max_source:
        return [(0, n_tokens)]
    k = 1 + int(np.ceil((n_tokens - max_source) / stride))
    out = []
    for i in range(k):
        a = i * stride
        b = min(n_tokens, a + max_source)
        out.append((a, b))
        if b >= n_tokens:
            break
    return out


def cache_key(cfg: Config, dataset: str, checkpoint: str) -> str:
    payload = json.dumps(
        {
            "dataset": dataset,
            "checkpoint": checkpoint,
            "max_length": cfg.max_length,
            "stride": cfg.stride,
            "max_windows": cfg.max_windows_per_element,
            "split_seed": cfg.split_seed,
            "max_train_elements": cfg.max_train_elements,
            "min_code_chars": cfg.min_code_chars,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


class TokenizerManager:
    def __init__(self, checkpoint: str):
        from transformers import AutoTokenizer

        self.checkpoint = checkpoint
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
        # tokens available for source content after reserving [CLS]/[SEP]
        self.n_special = self.tokenizer.num_special_tokens_to_add(pair=False)

    def usable_length(self, max_length: int) -> int:
        return max_length - self.n_special

    def encode_windows(
        self, code: str, max_length: int, stride: int, max_windows: int
    ) -> List[Tuple[List[int], List[int]]]:
        tok = self.tokenizer
        ids = tok.encode(code, add_special_tokens=False, truncation=False)
        T = self.usable_length(max_length)
        bounds = window_bounds(len(ids), T, stride)
        if len(bounds) > max_windows:
            # keep the head and tail, which carry signature and closing structure
            head = bounds[: max_windows // 2]
            tail = bounds[-(max_windows - len(head)) :]
            bounds = head + tail
        out = []
        for a, b in bounds:
            piece = tok.build_inputs_with_special_tokens(ids[a:b])
            mask = [1] * len(piece)
            pad = max_length - len(piece)
            if pad > 0:
                piece = piece + [tok.pad_token_id] * pad
                mask = mask + [0] * pad
            out.append((piece[:max_length], mask[:max_length]))
        return out


def build_windows(
    df: pd.DataFrame,
    labels: Sequence[str],
    tm: TokenizerManager,
    cfg: Config,
    split: str,
) -> WindowedSplit:
    sub = df[df["split"] == split].reset_index(drop=True)
    all_ids: List[List[int]] = []
    all_mask: List[List[int]] = []
    eidx: List[int] = []
    for i, code in enumerate(sub["code"].tolist()):
        for piece, mask in tm.encode_windows(
            code, cfg.max_length, cfg.stride, cfg.max_windows_per_element
        ):
            all_ids.append(piece)
            all_mask.append(mask)
            eidx.append(i)
    return WindowedSplit(
        input_ids=np.asarray(all_ids, dtype=np.int32),
        attention_mask=np.asarray(all_mask, dtype=np.int8),
        element_index=np.asarray(eidx, dtype=np.int32),
        # float32, not int8: preserves NaN for DACOS's undefined-at-this-
        # granularity cells. See the WindowedSplit docstring.
        labels=sub[list(labels)].to_numpy(dtype=np.float32),
        elements=sub[
            [c for c in ("sample_id", "project_id", "granularity", "code_hash") if c in sub]
        ].copy(),
    )


def build_or_load(
    df: pd.DataFrame,
    labels: Sequence[str],
    cfg: Config,
    dataset: str,
    checkpoint: str,
    splits: Sequence[str] = ("train", "val", "test"),
) -> Dict[str, WindowedSplit]:
    key = cache_key(cfg, dataset, checkpoint)
    cdir = os.path.join(cfg.dir_data, f"windows_{dataset}_{key}")
    os.makedirs(cdir, exist_ok=True)

    tm: Optional[TokenizerManager] = None
    out: Dict[str, WindowedSplit] = {}
    for split in splits:
        npz = os.path.join(cdir, f"{split}.npz")
        pq = os.path.join(cdir, f"{split}_elements.parquet")
        if os.path.exists(npz) and os.path.exists(pq):
            z = np.load(npz)
            out[split] = WindowedSplit(
                input_ids=z["input_ids"],
                attention_mask=z["attention_mask"],
                element_index=z["element_index"],
                labels=z["labels"],
                elements=pd.read_parquet(pq),
            )
            print(f"[windows] cache hit  {dataset}/{split}: "
                  f"{out[split].n_chunks} chunks / {out[split].n_elements} elements")
            continue
        if tm is None:
            tm = TokenizerManager(checkpoint)
        ws = build_windows(df, labels, tm, cfg, split)
        np.savez_compressed(
            npz,
            input_ids=ws.input_ids,
            attention_mask=ws.attention_mask,
            element_index=ws.element_index,
            labels=ws.labels,
        )
        ws.elements.to_parquet(pq, index=False)
        out[split] = ws
        multi = int((ws.window_counts() > 1).sum())
        print(f"[windows] built      {dataset}/{split}: {ws.n_chunks} chunks / "
              f"{ws.n_elements} elements ({multi} with K>1)")
    return out


def window_statistics(ws: WindowedSplit) -> Dict[str, float]:
    counts = ws.window_counts()
    return {
        "n_elements": int(len(counts)),
        "n_chunks": int(counts.sum()),
        "mean_windows": float(counts.mean()) if len(counts) else 0.0,
        "max_windows": int(counts.max()) if len(counts) else 0,
        "pct_multi_window": float((counts > 1).mean() * 100) if len(counts) else 0.0,
    }
