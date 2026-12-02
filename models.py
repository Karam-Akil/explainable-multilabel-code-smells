"""R3: ModelManager. Encoder + multi-label head, trained for a free-tier GPU.

Memory strategy: chunk-level supervision, AMP, gradient accumulation, gradient
checkpointing on demand, and a resumable per-(encoder, seed, dataset) run
directory so that a disconnected Colab session loses at most one epoch.
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import ENCODERS, Config
from .features import WindowedSplit


def set_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def peak_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    except Exception:
        pass
    return 0.0


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


class MultiLabelEncoder:
    """AutoModel trunk + linear multi-label head (manuscript Eqs. 4-6)."""

    def __init__(self, checkpoint: str, n_labels: int, gradient_checkpointing: bool = False):
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel

        self.checkpoint = checkpoint
        self.n_labels = n_labels
        conf = AutoConfig.from_pretrained(checkpoint)
        self.trunk = AutoModel.from_pretrained(checkpoint, config=conf)
        if gradient_checkpointing:
            self.trunk.gradient_checkpointing_enable()
        hidden = conf.hidden_size
        self.head = nn.Linear(hidden, n_labels)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def to(self, device):
        self.trunk.to(device)
        self.head.to(device)
        return self

    def parameters(self):
        return list(self.trunk.parameters()) + list(self.head.parameters())

    def train(self):
        self.trunk.train()
        self.head.train()

    def eval(self):
        self.trunk.eval()
        self.head.eval()

    def pooled(self, input_ids, attention_mask):
        """Mean pooling over non-padding tokens. Preferred over the CLS vector
        because several of the compared checkpoints have no NSP-style pooled
        output, and mean pooling is defined identically for all of them."""
        import torch

        out = self.trunk(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def logits(self, input_ids, attention_mask):
        return self.head(self.pooled(input_ids, attention_mask))

    def state_dict(self):
        return {"trunk": self.trunk.state_dict(), "head": self.head.state_dict()}

    def load_state_dict(self, sd):
        self.trunk.load_state_dict(sd["trunk"])
        self.head.load_state_dict(sd["head"])


def compute_pos_weight(y: np.ndarray, cap: float) -> np.ndarray:
    """neg/pos ratio per label, capped so that a very rare label cannot
    dominate the gradient and destabilise training.

    `y` may contain NaN (a label undefined at that element's granularity), and
    both the positive and negative counts must come from DEFINED rows only --
    an undefined cell is neither a positive nor a negative example for this
    label. For a label with no missing cells this reduces exactly to the
    original len(y)-based computation."""
    y = np.asarray(y, dtype=np.float64)
    defined = ~np.isnan(y)
    pos = np.nansum(np.where(defined, y, 0.0), axis=0)
    neg = defined.sum(axis=0) - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return np.clip(w, 1.0, cap)


def _loader(ws: WindowedSplit, batch_size: int, shuffle: bool, seed: int, chunk_labels: bool):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ids = torch.from_numpy(ws.input_ids.astype(np.int64))
    mask = torch.from_numpy(ws.attention_mask.astype(np.int64))
    if chunk_labels:
        y = torch.from_numpy(ws.chunk_labels().astype(np.float32))
    else:
        y = torch.from_numpy(ws.labels[ws.element_index].astype(np.float32))
    eidx = torch.from_numpy(ws.element_index.astype(np.int64))
    ds = TensorDataset(ids, mask, y, eidx)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None,
                      num_workers=0, pin_memory=torch.cuda.is_available())


@dataclass
class TrainResult:
    run_id: str
    encoder: str
    dataset: str
    seed: int
    best_epoch: int
    best_val_macro_f1: float
    train_seconds: float
    peak_vram_gb: float
    history: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def run_id_for(dataset: str, encoder: str, seed: int) -> str:
    return f"{dataset}__{encoder}__seed{seed}"


def train_one(
    cfg: Config,
    dataset: str,
    encoder: str,
    seed: int,
    windows: Dict[str, WindowedSplit],
    labels: Sequence[str],
    resume: bool = True,
) -> Tuple[TrainResult, str]:
    """Train a single (dataset, encoder, seed). Returns the result and run dir."""
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from transformers import get_linear_schedule_with_warmup

    rid = run_id_for(dataset, encoder, seed)
    rdir = os.path.join(cfg.dir_runs, rid)
    os.makedirs(rdir, exist_ok=True)
    result_path = os.path.join(rdir, "train_result.json")
    ckpt_path = os.path.join(rdir, "best.pt")

    if resume and os.path.exists(result_path) and os.path.exists(ckpt_path):
        with open(result_path, encoding="utf-8") as fh:
            print(f"[train] resume: {rid} already complete")
            return TrainResult(**json.load(fh)), rdir

    set_seed(seed)
    free_memory()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = ENCODERS.get(encoder, encoder)

    model = MultiLabelEncoder(checkpoint, len(labels)).to(device)
    tr, va = windows["train"], windows["val"]

    chunk_sup = cfg.supervision == "chunk"
    train_loader = _loader(tr, cfg.batch_size, True, seed, chunk_sup)
    val_loader = _loader(va, cfg.eval_batch_size, False, seed, chunk_sup)

    pw = compute_pos_weight(tr.chunk_labels() if chunk_sup else tr.labels, cfg.pos_weight_cap)
    pos_weight_t = torch.tensor(pw, dtype=torch.float32, device=device)

    def masked_bce(logits: "torch.Tensor", y: "torch.Tensor") -> "torch.Tensor":
        """BCE restricted to DEFINED cells.

        `y` may carry NaN for a label undefined at an element's granularity.
        NaN cannot be fed to BCEWithLogitsLoss (it would poison the whole
        batch's loss to NaN), so undefined cells are replaced with a dummy 0
        target and then excluded from the mean via the mask -- the dummy value
        never contributes, it only avoids propagating NaN through the
        elementwise loss before that exclusion happens. For a batch with no
        missing cells (every SmellyCode++ batch, and any DACOS batch where
        every sampled element happens to define every label) this is
        numerically identical to `nn.BCEWithLogitsLoss(pos_weight=...)` with
        the default 'mean' reduction.
        """
        mask = ~torch.isnan(y)
        y_safe = torch.where(mask, y, torch.zeros_like(y))
        per_cell = nn.functional.binary_cross_entropy_with_logits(
            logits, y_safe, pos_weight=pos_weight_t, reduction="none"
        )
        per_cell = per_cell * mask.to(per_cell.dtype)
        denom = mask.sum().clamp(min=1)
        return per_cell.sum() / denom

    steps_per_epoch = max(1, len(train_loader) // max(cfg.grad_accum, 1))
    total_steps = steps_per_epoch * cfg.epochs
    optim = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_linear_schedule_with_warmup(
        optim, int(total_steps * cfg.warmup_ratio), total_steps
    )
    use_amp = cfg.fp16 and device.type == "cuda"
    # torch.cuda.amp.GradScaler was deprecated in 2.4 in favour of
    # torch.amp.GradScaler("cuda", ...). Prefer the modern spelling and fall
    # back, so this works across the torch versions Colab has shipped without
    # emitting a FutureWarning on every run.
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    from .metrics import multilabel_metrics
    from .postproc import aggregate_chunks, select_thresholds

    best_score, best_epoch, bad_epochs = -np.inf, -1, 0
    history: List[Dict[str, float]] = []
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        running, nb = 0.0, 0
        optim.zero_grad(set_to_none=True)
        for step, (ids, mask, y, _) in enumerate(train_loader):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model.logits(ids, mask)
                loss = masked_bce(logits, y) / cfg.grad_accum
            scaler.scale(loss).backward()
            running += float(loss.item()) * cfg.grad_accum
            nb += 1
            if (step + 1) % cfg.grad_accum == 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optim)
                scaler.update()
                sched.step()
                optim.zero_grad(set_to_none=True)
            if cfg.log_every and step % cfg.log_every == 0:
                print(f"    [{rid}] epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running / max(nb, 1):.4f}")

        val_chunk = _predict_chunks(model, val_loader, device, use_amp)
        val_prob, _ = aggregate_chunks(val_chunk, va.element_index, "max")

        # Select the epoch on TUNED thresholds, not a fixed 0.5.
        #
        # With pos_weight up to `pos_weight_cap` on labels at 1-5% prevalence,
        # the head deliberately pushes probabilities up, so a 0.5 cut-off sits
        # in the wrong place and macro-F1 collapses to roughly what
        # predict-everything-positive scores. Selecting the best epoch on that
        # number picks the wrong checkpoint, and printing it makes a model that
        # ranks well look broken. Thresholds are fitted on validation only, so
        # this leaks nothing from test.
        thr = select_thresholds(va.labels, val_prob, cfg.threshold_grid_steps)
        m = multilabel_metrics(va.labels, val_prob, thr)
        m_half = multilabel_metrics(va.labels, val_prob, np.full(len(labels), 0.5))
        history.append({"epoch": epoch, "train_loss": running / max(nb, 1),
                        "f1_macro_at_0.5": m_half["f1_macro"],
                        "thresholds": [round(float(t), 4) for t in thr], **m})
        print(f"  [{rid}] epoch {epoch}: loss {running / max(nb,1):.4f} "
              f"val macro-F1 {m['f1_macro']:.4f} (tuned) / "
              f"{m_half['f1_macro']:.4f} (at 0.5)  micro-F1 {m['f1_micro']:.4f}")

        if m["f1_macro"] > best_score:
            best_score, best_epoch, bad_epochs = m["f1_macro"], epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stopping_patience:
                print(f"  [{rid}] early stop at epoch {epoch}")
                break

    res = TrainResult(
        run_id=rid,
        encoder=encoder,
        dataset=dataset,
        seed=seed,
        best_epoch=best_epoch,
        best_val_macro_f1=float(best_score),
        train_seconds=round(time.time() - t0, 1),
        peak_vram_gb=peak_vram_gb(),
        history=history,
    )
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(res.to_dict(), fh, indent=2)

    del model, optim, sched
    free_memory()
    return res, rdir


def _predict_chunks(model, loader, device, use_amp: bool) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for ids, mask, _, _ in loader:
            ids, mask = ids.to(device), mask.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model.logits(ids, mask)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.n_labels))


def _torch_load(path: str, device):
    """Load a checkpoint across torch versions.

    torch>=2.6 defaults `weights_only=True`; older versions do not know the
    kwarg. The checkpoints written here contain only tensors and OrderedDicts,
    so weights_only is safe and preferred where available.
    """
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def predict_split(
    cfg: Config,
    run_dir: str,
    encoder: str,
    ws: WindowedSplit,
    n_labels: int,
    split_name: str,
    overwrite: bool = False,
) -> np.ndarray:
    """Chunk-level probabilities for one split, cached to the run directory.

    Saving chunk probabilities (not element probabilities) is what makes R4,
    R5 and R6 re-runnable in seconds without touching the GPU.
    """
    import torch

    path = os.path.join(run_dir, f"chunk_prob_{split_name}.npy")
    if os.path.exists(path) and not overwrite:
        return np.load(path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = ENCODERS.get(encoder, encoder)
    model = MultiLabelEncoder(checkpoint, n_labels).to(device)
    # weights_only=True is the torch>=2.6 default and is correct here (the
    # checkpoint holds only tensors and OrderedDicts), but older torch does not
    # accept the kwarg at all, so it is passed conditionally rather than
    # relying on whichever default the installed version happens to have.
    model.load_state_dict(_torch_load(os.path.join(run_dir, "best.pt"), device))
    loader = _loader(ws, cfg.eval_batch_size, False, 0, True)
    probs = _predict_chunks(model, loader, device, cfg.fp16 and device.type == "cuda")
    np.save(path, probs)
    np.save(os.path.join(run_dir, f"element_index_{split_name}.npy"), ws.element_index)
    np.save(os.path.join(run_dir, f"labels_{split_name}.npy"), ws.labels)
    del model
    free_memory()
    return probs
