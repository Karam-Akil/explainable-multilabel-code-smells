"""R7: ExplainerManager + FaithfulnessAnalyzer (manuscript Eqs. 13-17).

Implementation notes that MUST be reported in the manuscript, because they are
choices a reviewer will ask about:

* Integrated Gradients, Expected Gradients, DeepSHAP, SHAP and LIME are the
  Captum implementations (LayerIntegratedGradients, GradientShap, DeepLiftShap,
  KernelShap, Lime) applied to the embedding layer. Captum's GradientShap is
  the Expected Gradients estimator of Erion et al.; DeepLiftShap is DeepSHAP.
* Subword attributions are mapped to lexical tokens by SUM, applied identically
  for every explainer.
* The masking baseline is the tokenizer pad embedding, again identical for
  every explainer, so deletion and insertion curves are comparable.
* CEM PP/PN is a greedy token-level search, not the original optimisation of
  Dhurandhar et al. It is reported as such.
* Attribution stability uses two semantics-preserving transformations that
  preserve token count (consistent identifier renaming, and whitespace
  reformatting), so alignment is positional and exact. Variants whose token
  count changes are discarded and counted as alignment failures.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from .config import Config


# --------------------------------------------------------------------------
# semantics-preserving variants (for stability, Eq. 17)
# --------------------------------------------------------------------------
_JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "instanceof", "int", "interface", "long", "native", "new",
    "package", "private", "protected", "public", "return", "short", "static",
    "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "try", "void", "volatile", "while", "true", "false", "null",
    "String", "System", "Object", "List", "Map",
}
_IDENT = re.compile(r"\b[a-z][A-Za-z0-9_]{2,}\b")


def variant_rename(code: str, seed: int = 0) -> str:
    """Consistent alpha-renaming of local identifiers."""
    rng = np.random.default_rng(seed)
    names = [n for n in dict.fromkeys(_IDENT.findall(code)) if n not in _JAVA_KEYWORDS]
    if not names:
        return code
    mapping = {n: f"v{rng.integers(1000, 9999)}x{i}" for i, n in enumerate(names[:40])}
    out = code
    for old, new in mapping.items():
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def variant_whitespace(code: str, seed: int = 0) -> str:
    """Reformat spacing without altering tokens."""
    out = re.sub(r"[ \t]+", " ", code)
    out = re.sub(r"\n{2,}", "\n", out)
    return out.replace(" ;", ";").replace("{ ", "{\n").replace(" }", "\n}")


VARIANT_FNS: List[Callable[[str, int], str]] = [variant_rename, variant_whitespace]


# --------------------------------------------------------------------------
# scoring function wrapper
# --------------------------------------------------------------------------
class ScoredModel:
    """Wraps the trained encoder so every explainer sees one identical
    file-level probability function f_c(.), as required by Section 3.8."""

    def __init__(self, model, tokenizer, device, max_length: int, use_amp: bool = True):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.use_amp = use_amp
        self.model.eval()

    def embedding_layer(self):
        return self.model.trunk.get_input_embeddings()

    def encode(self, code: str) -> Tuple["object", "object"]:
        import torch

        enc = self.tokenizer(
            code,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    def prob_from_ids(self, input_ids, attention_mask) -> np.ndarray:
        import torch

        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                enabled=self.use_amp and self.device.type == "cuda"):
                logits = self.model.logits(input_ids, attention_mask)
            return torch.sigmoid(logits.float()).cpu().numpy()

    def forward_for_attribution(self, target: int):
        import torch

        def fn(input_ids, attention_mask):
            logits = self.model.logits(input_ids, attention_mask)
            return torch.sigmoid(logits)[:, target]

        return fn


# --------------------------------------------------------------------------
# subword -> lexical token mapping
# --------------------------------------------------------------------------
def subword_to_lexical(tokenizer, input_ids) -> List[List[int]]:
    """Group subword positions into lexical tokens. Groups start at each token
    whose decoded form begins a new word for the tokenizer in use."""
    toks = tokenizer.convert_ids_to_tokens(input_ids)
    groups: List[List[int]] = []
    special = set(tokenizer.all_special_tokens)
    for i, t in enumerate(toks):
        if t in special:
            continue
        starts_word = t.startswith("Ġ") or t.startswith("▁") or not groups
        if not (t.startswith("##") or (not starts_word and groups)):
            groups.append([i])
        else:
            if groups:
                groups[-1].append(i)
            else:
                groups.append([i])
    return groups


def pool_attributions(attr: np.ndarray, groups: List[List[int]]) -> np.ndarray:
    """Fixed SUM rule, reported once and used for every explainer."""
    return np.array([float(attr[idx].sum()) for idx in groups], dtype=np.float64)


# --------------------------------------------------------------------------
# explainers
# --------------------------------------------------------------------------
def _token_attr_gradient(sm: ScoredModel, input_ids, attention_mask, target: int, method: str,
                         cfg: Config) -> np.ndarray:
    import torch
    from captum.attr import (DeepLiftShap, GradientShap, LayerIntegratedGradients)

    emb = sm.embedding_layer()
    pad_id = sm.tokenizer.pad_token_id or 0
    baseline = torch.full_like(input_ids, pad_id)

    def fwd(ids, mask):
        return torch.sigmoid(sm.model.logits(ids, mask))[:, target]

    if method == "integrated_gradients":
        lig = LayerIntegratedGradients(fwd, emb)
        att = lig.attribute(
            inputs=input_ids, baselines=baseline,
            additional_forward_args=(attention_mask,), n_steps=cfg.ig_steps,
            internal_batch_size=4,
        )
        return att.sum(dim=-1).squeeze(0).detach().cpu().numpy()

    # embedding-space methods
    with torch.no_grad():
        inp_emb = emb(input_ids)
        base_emb = emb(baseline).repeat(max(cfg.eg_samples, 2), 1, 1)

    def fwd_emb(e, mask):
        out = sm.model.trunk(inputs_embeds=e, attention_mask=mask)
        h = out.last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
        return torch.sigmoid(sm.model.head(pooled))[:, target]

    if method == "expected_gradients":
        gs = GradientShap(fwd_emb)
        att = gs.attribute(inp_emb, baselines=base_emb,
                           additional_forward_args=(attention_mask,),
                           n_samples=cfg.eg_samples, stdevs=0.05)
    elif method == "deepshap":
        ds = DeepLiftShap(fwd_emb)
        att = ds.attribute(inp_emb, baselines=base_emb,
                           additional_forward_args=(attention_mask,))
    else:
        raise ValueError(method)
    return att.sum(dim=-1).squeeze(0).detach().cpu().numpy()


def _token_attr_perturbation(sm: ScoredModel, input_ids, attention_mask, target: int,
                             groups: List[List[int]], method: str, cfg: Config) -> np.ndarray:
    """KernelSHAP / LIME / occlusion over LEXICAL token groups.

    Grouping first keeps the number of coalitions tractable, which is what makes
    these methods runnable on a free-tier GPU at all.
    """
    import torch
    from captum.attr import KernelShap, Lime

    pad_id = sm.tokenizer.pad_token_id or 0
    n_groups = len(groups)
    mask_tensor = torch.zeros_like(input_ids)
    for gi, idx in enumerate(groups):
        for i in idx:
            mask_tensor[0, i] = gi
    # positions not in any group (specials/padding) attach to group 0 but are
    # frozen by the baseline, so they cannot receive attribution
    baseline = torch.full_like(input_ids, pad_id)

    def fwd(ids):
        return torch.sigmoid(sm.model.logits(ids, attention_mask))[:, target]

    if method == "shap":
        expl = KernelShap(fwd)
        n = cfg.shap_nsamples
    elif method == "lime":
        expl = Lime(fwd)
        n = cfg.lime_nsamples
    elif method == "counterfactual_deletion":
        # single-token occlusion ranking
        with torch.no_grad():
            base = float(fwd(input_ids).item())
            scores = np.zeros(n_groups)
            for gi, idx in enumerate(groups):
                ids = input_ids.clone()
                ids[0, idx] = pad_id
                scores[gi] = base - float(fwd(ids).item())
        return scores
    else:
        raise ValueError(method)

    with torch.no_grad():
        att = expl.attribute(
            input_ids, baselines=baseline, feature_mask=mask_tensor,
            n_samples=n, show_progress=False,
        )
    per_pos = att.squeeze(0).detach().cpu().numpy().astype(np.float64)
    return np.array([float(per_pos[idx].mean()) for idx in groups])


def _token_attr_cem(sm: ScoredModel, input_ids, attention_mask, target: int,
                    groups: List[List[int]], cfg: Config) -> np.ndarray:
    """Greedy contrastive search.

    Pertinent negative: tokens whose removal most reduces the probability.
    Pertinent positive: tokens that alone sustain the probability.
    The returned score is PP - PN, so a high value means the token both
    supports the prediction and is necessary for it.
    """
    import torch

    pad_id = sm.tokenizer.pad_token_id or 0

    def prob(ids) -> float:
        with torch.no_grad():
            return float(torch.sigmoid(sm.model.logits(ids, attention_mask))[0, target].item())

    base = prob(input_ids)
    n_groups = len(groups)
    budget = min(cfg.cem_iterations, n_groups)
    pn = np.zeros(n_groups)
    pp = np.zeros(n_groups)

    only = torch.full_like(input_ids, pad_id)
    for gi in range(n_groups):
        idx = groups[gi]
        removed = input_ids.clone()
        removed[0, idx] = pad_id
        pn[gi] = base - prob(removed)
        if gi < budget:
            kept = torch.full_like(input_ids, pad_id)
            kept[0, idx] = input_ids[0, idx]
            pp[gi] = prob(kept)
    if pp.max() > 0:
        pp = pp / pp.max()
    if np.abs(pn).max() > 0:
        pn = pn / np.abs(pn).max()
    return pp + pn


def attribute(
    sm: ScoredModel, code: str, target: int, method: str, cfg: Config
) -> Tuple[np.ndarray, List[List[int]], float]:
    """Returns (lexical attributions, groups, seconds)."""
    t0 = time.time()
    input_ids, attention_mask = sm.encode(code)
    groups = subword_to_lexical(sm.tokenizer, input_ids[0].tolist())
    if not groups:
        return np.zeros(0), groups, 0.0

    if method in ("integrated_gradients", "expected_gradients", "deepshap"):
        raw = _token_attr_gradient(sm, input_ids, attention_mask, target, method, cfg)
        attr = pool_attributions(raw, groups)
    elif method in ("shap", "lime", "counterfactual_deletion"):
        attr = _token_attr_perturbation(sm, input_ids, attention_mask, target, groups, method, cfg)
    elif method == "cem":
        attr = _token_attr_cem(sm, input_ids, attention_mask, target, groups, cfg)
    else:
        raise ValueError(method)
    return attr, groups, time.time() - t0


# --------------------------------------------------------------------------
# faithfulness (Eqs. 13-16)
# --------------------------------------------------------------------------
def deletion_insertion_curves(
    sm: ScoredModel, code: str, target: int, attr: np.ndarray,
    groups: List[List[int]], steps: int
) -> Dict[str, object]:
    import torch

    input_ids, attention_mask = sm.encode(code)
    pad_id = sm.tokenizer.pad_token_id or 0
    order = np.argsort(-np.abs(attr))
    M = len(groups)

    def prob(ids) -> float:
        return float(sm.prob_from_ids(ids, attention_mask)[0, target])

    fracs = [m / steps for m in range(steps + 1)]
    del_curve, ins_curve, drops, masses = [], [], [], []
    base = prob(input_ids)
    cum_mass = 0.0
    for q in fracs:
        k = int(np.floor(q * M))
        top = order[:k]
        flat = [i for gi in top for i in groups[gi]]

        d_ids = input_ids.clone()
        if flat:
            d_ids[0, flat] = pad_id
        pd_ = prob(d_ids)
        del_curve.append(pd_)
        drops.append(base - pd_)

        i_ids = torch.full_like(input_ids, pad_id)
        if flat:
            i_ids[0, flat] = input_ids[0, flat]
        ins_curve.append(prob(i_ids))

        cum_mass = float(np.abs(attr[top]).sum()) if k else 0.0
        masses.append(cum_mass)

    del_auc = float(np.trapezoid(del_curve, fracs)) if hasattr(np, "trapezoid") else float(np.trapz(del_curve, fracs))
    ins_auc = float(np.trapezoid(ins_curve, fracs)) if hasattr(np, "trapezoid") else float(np.trapz(ins_curve, fracs))
    if len(set(masses[1:])) > 1 and len(set(drops[1:])) > 1:
        sel = float(spearmanr(masses[1:], drops[1:]).statistic)
    else:
        sel = float("nan")
    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "selectivity": sel,
        "base_prob": base,
        "deletion_curve": del_curve,
        "insertion_curve": ins_curve,
    }


def attribution_stability(
    sm: ScoredModel, code: str, target: int, method: str, cfg: Config,
    reference: np.ndarray
) -> Tuple[float, int]:
    """Cosine similarity of attributions across semantics-preserving variants.
    Returns (mean cosine, alignment failures)."""
    sims, failures = [], 0
    for i, fn in enumerate(VARIANT_FNS[: cfg.stability_variants]):
        try:
            variant = fn(code, cfg.explain_seed + i)
            attr_v, groups_v, _ = attribute(sm, variant, target, method, cfg)
        except Exception:
            failures += 1
            continue
        if len(attr_v) != len(reference):
            failures += 1
            continue
        na, nb = np.linalg.norm(reference), np.linalg.norm(attr_v)
        if na == 0 or nb == 0:
            failures += 1
            continue
        sims.append(float(np.dot(reference, attr_v) / (na * nb)))
    return (float(np.mean(sims)) if sims else float("nan")), failures


# --------------------------------------------------------------------------
# benchmark driver
# --------------------------------------------------------------------------
def select_explanation_subset(
    labels: Sequence[str], y: np.ndarray, prob: np.ndarray, n: int, seed: int
) -> List[Tuple[int, int]]:
    """Stratified (element, target label) pairs: prefer confident true positives
    so that the deletion curve has room to fall."""
    rng = np.random.default_rng(seed)
    picks: List[Tuple[int, int]] = []
    per_label = max(1, n // max(len(labels), 1))
    for c in range(len(labels)):
        pos = np.flatnonzero(y[:, c] == 1)
        if len(pos) == 0:
            continue
        ranked = pos[np.argsort(-prob[pos, c])]
        take = ranked[: per_label * 3]
        if len(take) > per_label:
            take = rng.choice(take, size=per_label, replace=False)
        picks.extend((int(i), c) for i in take)
    rng.shuffle(picks)
    return picks[:n]


def run_explainer_benchmark(
    sm: ScoredModel,
    codes: Sequence[str],
    subset: Sequence[Tuple[int, int]],
    cfg: Config,
) -> Dict[str, object]:
    from .models import peak_vram_gb, free_memory

    per_sample: Dict[str, List[Dict[str, float]]] = {}
    summary: List[Dict[str, object]] = []

    for method in cfg.explainers:
        rows: List[Dict[str, float]] = []
        free_memory()
        t_start = time.time()
        for elem_idx, target in subset:
            code = codes[elem_idx]
            try:
                attr, groups, secs = attribute(sm, code, target, method, cfg)
                if len(attr) == 0:
                    continue
                curves = deletion_insertion_curves(
                    sm, code, target, attr, groups, cfg.perturbation_steps
                )
                stab, fails = attribution_stability(sm, code, target, method, cfg, attr)
                rows.append(
                    {
                        "element": int(elem_idx),
                        "label": int(target),
                        "deletion_auc": curves["deletion_auc"],
                        "insertion_auc": curves["insertion_auc"],
                        "selectivity": curves["selectivity"],
                        "stability": stab,
                        "alignment_failures": fails,
                        "seconds": secs,
                        "n_tokens": len(groups),
                    }
                )
            except Exception as exc:  # a failed explainer is reported, not hidden
                rows.append(
                    {
                        "element": int(elem_idx), "label": int(target),
                        "deletion_auc": float("nan"), "insertion_auc": float("nan"),
                        "selectivity": float("nan"), "stability": float("nan"),
                        "alignment_failures": 0, "seconds": float("nan"),
                        "n_tokens": 0, "error": str(exc)[:200],
                    }
                )
        per_sample[method] = rows
        ok = [r for r in rows if not np.isnan(r["deletion_auc"])]
        summary.append(
            {
                "explainer": method,
                "n_ok": len(ok),
                "n_failed": len(rows) - len(ok),
                "deletion_auc": float(np.mean([r["deletion_auc"] for r in ok])) if ok else float("nan"),
                "deletion_auc_sd": float(np.std([r["deletion_auc"] for r in ok], ddof=1)) if len(ok) > 1 else 0.0,
                "insertion_auc": float(np.mean([r["insertion_auc"] for r in ok])) if ok else float("nan"),
                "insertion_auc_sd": float(np.std([r["insertion_auc"] for r in ok], ddof=1)) if len(ok) > 1 else 0.0,
                "selectivity": float(np.nanmean([r["selectivity"] for r in ok])) if ok else float("nan"),
                "stability": float(np.nanmean([r["stability"] for r in ok])) if ok else float("nan"),
                "seconds_per_sample": float(np.mean([r["seconds"] for r in ok])) if ok else float("nan"),
                "peak_vram_gb": peak_vram_gb(),
                "wall_seconds": round(time.time() - t_start, 1),
            }
        )
        print(f"[explain] {method:26s} DelAUC={summary[-1]['deletion_auc']:.4f} "
              f"InsAUC={summary[-1]['insertion_auc']:.4f} "
              f"{summary[-1]['seconds_per_sample']:.2f}s/sample "
              f"({summary[-1]['n_failed']} failed)")
    return {"summary": summary, "per_sample": per_sample}
