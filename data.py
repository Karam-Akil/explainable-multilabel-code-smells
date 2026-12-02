"""R1: loading, schema validation, duplicate audit, project-wise splitting.

The unit of analysis is a *source element* (a class or a method). Every element
carries a project identifier, and splits are made over projects so that no
project appears in more than one partition.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DACOS_LABELS, SMELLYCODE_LABELS, Config

REQUIRED_COLUMNS = ["sample_id", "project_id", "code", "granularity"]


# --------------------------------------------------------------------------
# normalisation and hashing
# --------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_LINE_COMMENT = re.compile(r"//[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def normalise_code(code: str) -> str:
    """Whitespace- and comment-insensitive form, used only for duplicate detection."""
    if not isinstance(code, str):
        return ""
    text = _BLOCK_COMMENT.sub(" ", code)
    text = _LINE_COMMENT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def code_hash(code: str, normalised: bool = True) -> str:
    payload = normalise_code(code) if normalised else (code or "")
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


# --------------------------------------------------------------------------
# SmellyCode++
# --------------------------------------------------------------------------
SMELLY_METRIC_COLUMNS = [
    "Logical Lines", "Distinct Operators", "Distinct Operands", "Total Operators",
    "Total Operands", "Vocabulary", "Length", "Calculated Length", "Volume",
    "Difficulty", "Effort", "Time Required", "Bugs", "Cyclomatic Complexity",
]


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lowered = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    # relaxed contains-match
    for cand in candidates:
        for low, orig in lowered.items():
            if cand.lower().replace(" ", "") in low.replace(" ", "").replace("_", ""):
                return orig
    return None


def load_smellycode(cfg: Config) -> pd.DataFrame:
    """Load SmellyCode++.csv (figshare 10.6084/m9.figshare.28519385).

    Column names are matched tolerantly, because the published CSV has been
    re-exported by several downstream users. Anything unmatched raises, rather
    than being silently guessed.
    """
    path = cfg.smellycode_csv
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"SmellyCode++ CSV not found at {path!r}. Download from "
            "https://figshare.com/articles/dataset/SmellyCode_csv/28519385"
        )
    df = pd.read_csv(path, low_memory=False)

    col_code = _find_column(df, ["Code", "code", "source", "snippet"])
    if col_code is None:
        raise KeyError(f"no code column found. Columns present: {list(df.columns)[:40]}")

    col_project = _find_column(df, ["Project", "project_id", "project name", "repository"])
    col_gran = _find_column(df, ["Granularity", "Level", "type", "unit"])

    label_cols = {}
    for lab in SMELLYCODE_LABELS:
        col = _find_column(df, [lab, lab.replace(" ", ""), lab.replace(" ", "_")])
        if col is None:
            raise KeyError(
                f"label column for {lab!r} not found. Columns: {list(df.columns)[:40]}"
            )
        label_cols[lab] = col

    out = pd.DataFrame()
    out["code"] = df[col_code].astype(str)
    out["project_id"] = (
        df[col_project].astype(str) if col_project else "unknown_project"
    )
    if col_gran is not None:
        out["granularity"] = (
            df[col_gran].astype(str).str.lower()
            .str.replace(".*class.*", "class", regex=True)
            .str.replace(".*method.*", "method", regex=True)
        )
    else:
        out["granularity"] = "unknown"

    for lab, col in label_cols.items():
        out[lab] = _to_binary(df[col])

    for m in SMELLY_METRIC_COLUMNS:
        col = _find_column(df, [m])
        if col is not None:
            out[f"metric::{m}"] = pd.to_numeric(df[col], errors="coerce")

    out["dataset"] = "smellycode"
    out["sample_id"] = [f"sc_{i}" for i in range(len(out))]
    return out


def _to_binary(series: pd.Series) -> np.ndarray:
    if series.dtype == object:
        s = series.astype(str).str.strip().str.lower()
        return s.isin({"1", "true", "yes", "y", "smelly", "positive"}).astype(np.int8).to_numpy()
    return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(np.int8).to_numpy()


# --------------------------------------------------------------------------
# DACOS / DACOSX
# --------------------------------------------------------------------------
_INSERT_RE = re.compile(
    r"INSERT\s+INTO\s+[`\"]?(?P<table>\w+)[`\"]?\s*(?:\((?P<cols>[^)]*)\))?\s*VALUES\s*(?P<values>.+?);\s*$",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)


def _split_sql_tuples(blob: str) -> List[List[str]]:
    """Split a MySQL VALUES blob into rows, honouring quotes and escapes."""
    rows, cur, field_chars = [], [], []
    in_str = False
    quote = ""
    escape = False
    depth = 0
    for ch in blob:
        if in_str:
            if escape:
                field_chars.append(ch)
                escape = False
            elif ch == "\\":
                field_chars.append(ch)
                escape = True
            elif ch == quote:
                in_str = False
            else:
                field_chars.append(ch)
            continue
        if ch in "'\"":
            in_str, quote = True, ch
        elif ch == "(":
            depth += 1
            if depth == 1:
                cur, field_chars = [], []
        elif ch == ")":
            depth -= 1
            if depth == 0:
                cur.append("".join(field_chars).strip())
                rows.append(cur)
                cur, field_chars = [], []
        elif ch == "," and depth == 1:
            cur.append("".join(field_chars).strip())
            field_chars = []
        elif depth >= 1:
            field_chars.append(ch)
    return rows


def parse_sql_dump(path: str) -> Dict[str, pd.DataFrame]:
    """Very tolerant MySQL-dump reader for the DACOS artifact.

    Returns one DataFrame per table found. Column names come from the INSERT
    statement when present, otherwise from a preceding CREATE TABLE block.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    create_cols: Dict[str, List[str]] = {}
    for m in re.finditer(
        r"CREATE\s+TABLE\s+[`\"]?(\w+)[`\"]?\s*\((.*?)\)\s*ENGINE",
        text, re.IGNORECASE | re.DOTALL,
    ):
        table, body = m.group(1), m.group(2)
        cols = []
        for line in body.splitlines():
            line = line.strip().rstrip(",")
            cm = re.match(r"[`\"](\w+)[`\"]\s+\w", line)
            if cm:
                cols.append(cm.group(1))
        if cols:
            create_cols[table] = cols

    tables: Dict[str, List[List[str]]] = {}
    header: Dict[str, List[str]] = {}
    for m in _INSERT_RE.finditer(text):
        table = m.group("table")
        cols = m.group("cols")
        if cols:
            header[table] = [c.strip().strip("`\"") for c in cols.split(",")]
        elif table in create_cols:
            header[table] = create_cols[table]
        tables.setdefault(table, []).extend(_split_sql_tuples(m.group("values")))

    out: Dict[str, pd.DataFrame] = {}
    for table, rows in tables.items():
        cols = header.get(table)
        width = max(len(r) for r in rows)
        if not cols or len(cols) != width:
            cols = [f"c{i}" for i in range(width)]
        rows = [r + [None] * (width - len(r)) for r in rows]
        df = pd.DataFrame(rows, columns=cols)
        out[table] = df.replace({"NULL": None})
    return out


def load_dacos(cfg: Config) -> pd.DataFrame:
    """Load DACOS (zenodo 10.5281/zenodo.7570428) as an element-level table.

    DACOS ships as MySQL dumps of annotations. Several annotators label each
    snippet, so a majority vote produces the binary label. Set `dacos_csv` to
    bypass the SQL parser entirely if you have already exported a flat file.
    """
    if cfg.dacos_csv and os.path.exists(cfg.dacos_csv):
        df = pd.read_csv(cfg.dacos_csv, low_memory=False)
        return _normalise_dacos_frame(df, cfg)

    if getattr(cfg, "dacos_variant", "extended") == "extended":
        from .dacos_extended import SourceArchive, build_dacos_extended
        if not cfg.dacos_extended_sql or not os.path.exists(cfg.dacos_extended_sql):
            raise FileNotFoundError(
                f"DACOSExtended.sql not found at {cfg.dacos_extended_sql!r}. "
                "Download it from https://zenodo.org/records/7570428"
            )
        archive = SourceArchive(cfg.dacos_files_zip)
        print(f"[dacos] files.zip indexed: {len(archive):,} entries")
        tables = parse_sql_dump(cfg.dacos_extended_sql)
        print("[dacos] tables parsed:", {t: len(d) for t, d in tables.items()})
        return build_dacos_extended(tables, archive, DACOS_LABELS,
                                    vote_threshold=cfg.dacos_vote_threshold)

    if not cfg.dacos_main_sql or not os.path.exists(cfg.dacos_main_sql):
        raise FileNotFoundError(
            f"DACOS SQL not found at {cfg.dacos_main_sql!r}. Download from "
            "https://zenodo.org/records/7570428"
        )
    tables = parse_sql_dump(cfg.dacos_main_sql)
    report = {t: (len(d), list(d.columns)) for t, d in tables.items()}
    print("[dacos] tables parsed:")
    for t, (n, cols) in report.items():
        print(f"   {t:28s} rows={n:<8d} cols={cols}")

    snippet_tbl = _pick_table(tables, ["snippet", "code", "sample"])
    annot_tbl = _pick_table(tables, ["annotation", "label", "response", "vote"])
    if snippet_tbl is None or annot_tbl is None:
        raise RuntimeError(
            "Could not identify snippet/annotation tables automatically. "
            "Inspect the printed schema above, export a flat CSV with columns "
            "[sample_id, project_id, code, granularity, <label columns>], and set cfg.dacos_csv."
        )
    merged = _join_dacos(tables[snippet_tbl], tables[annot_tbl], cfg)
    return _normalise_dacos_frame(merged, cfg)


def _pick_table(tables: Dict[str, pd.DataFrame], keys: List[str]) -> Optional[str]:
    for name in tables:
        low = name.lower()
        if any(k in low for k in keys):
            return name
    return None


def _join_dacos(snippets: pd.DataFrame, annots: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    sid_s = _find_column(snippets, ["id", "snippet_id"])
    sid_a = _find_column(annots, ["snippet_id", "sample_id", "id"])
    code_c = _find_column(snippets, ["code", "snippet", "content", "text"])
    smell_c = _find_column(annots, ["smell", "smell_type", "type", "label_name"])
    vote_c = _find_column(annots, ["is_smell", "label", "answer", "value", "annotation"])
    proj_c = _find_column(snippets, ["project", "repository", "repo"])
    gran_c = _find_column(snippets, ["granularity", "type", "level"])
    if not all([sid_s, sid_a, code_c, smell_c, vote_c]):
        raise RuntimeError("DACOS join columns not resolvable; export a flat CSV instead.")

    annots = annots.copy()
    annots["_vote"] = _to_binary(annots[vote_c])
    grouped = (
        annots.groupby([sid_a, smell_c])["_vote"]
        .mean()
        .unstack(fill_value=0.0)
    )
    binary = (grouped >= cfg.dacos_vote_threshold).astype(np.int8)
    binary.columns = [_canonical_dacos_label(c) for c in binary.columns]

    snips = snippets.set_index(sid_s)
    out = binary.join(
        snips[[c for c in [code_c, proj_c, gran_c] if c]], how="inner"
    ).reset_index()
    out = out.rename(columns={code_c: "code"})
    if proj_c:
        out = out.rename(columns={proj_c: "project_id"})
    if gran_c:
        out = out.rename(columns={gran_c: "granularity"})
    out = out.rename(columns={out.columns[0]: "sample_id"})
    return out


def _canonical_dacos_label(raw: str) -> str:
    key = str(raw).lower().replace("_", " ").replace("-", " ")
    if "complex" in key:
        return "Complex Method"
    if "parameter" in key:
        return "Long Parameter List"
    if "abstraction" in key or "multifaceted" in key:
        return "Multifaceted Abstraction"
    return str(raw)


def _normalise_dacos_frame(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = pd.DataFrame()
    code_c = _find_column(df, ["code", "snippet", "content"])
    out["code"] = df[code_c].astype(str)
    proj_c = _find_column(df, ["project_id", "project", "repository"])
    out["project_id"] = df[proj_c].astype(str) if proj_c else "unknown_project"
    gran_c = _find_column(df, ["granularity", "level"])
    out["granularity"] = df[gran_c].astype(str).str.lower() if gran_c else "unknown"
    for lab in DACOS_LABELS:
        col = _find_column(df, [lab])
        out[lab] = _to_binary(df[col]) if col is not None else np.zeros(len(df), np.int8)
    sid = _find_column(df, ["sample_id", "id", "snippet_id"])
    out["sample_id"] = (
        df[sid].astype(str).radd("dacos_") if sid else [f"dacos_{i}" for i in range(len(df))]
    )
    out["dataset"] = "dacos"
    return out


# --------------------------------------------------------------------------
# audit + split
# --------------------------------------------------------------------------
@dataclass
class AuditReport:
    dataset: str
    n_raw: int
    n_after_clean: int
    n_dropped_short: int
    n_dropped_duplicate: int
    n_projects: int
    split_counts: Dict[str, int]
    split_projects: Dict[str, int]
    label_positives: Dict[str, Dict[str, int]]
    label_cardinality: float
    label_density: float
    cross_split_hash_overlap: int
    # DACOS leaves a label undefined when it does not apply at the element's
    # granularity.  Those cells are NaN, not 0, and must not be counted as
    # negatives - so prevalence is positives / defined, never positives / n.
    label_defined: Dict[str, Dict[str, int]] = field(default_factory=dict)
    label_prevalence: Dict[str, float] = field(default_factory=dict)
    # Duplicate-merge accounting. `label_positives_before_dedup` vs
    # `..._after_dedup` shows what deduplication cost, which Table 7 must
    # report: identical code is common in both corpora and the numbers move.
    label_positives_before_dedup: Dict[str, int] = field(default_factory=dict)
    label_positives_after_dedup: Dict[str, int] = field(default_factory=dict)
    label_duplicate_conflicts: Dict[str, int] = field(default_factory=dict)
    split_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def clean_and_audit(
    df: pd.DataFrame, labels: List[str], cfg: Config
) -> Tuple[pd.DataFrame, AuditReport]:
    dataset = str(df["dataset"].iloc[0])
    n_raw = len(df)

    df = df.copy()
    df["code"] = df["code"].fillna("").astype(str)
    short_mask = df["code"].str.len() < cfg.min_code_chars
    n_short = int(short_mask.sum())
    df = df.loc[~short_mask].copy()

    df["code_hash"] = [code_hash(c, cfg.dedup_normalised) for c in df["code"]]
    before = len(df)

    # Duplicate code is MERGED, not dropped.
    #
    # `drop_duplicates(keep="first")` keeps one arbitrary row and discards the
    # rest -- along with their labels. That is destructive in both datasets:
    #   * SmellyCode++ repeats identical code across projects/versions, and the
    #     copies do not always carry the same verdict. Keeping "first" threw
    #     away 60% of Feature Envy and 67% of Long Method positives, because
    #     the smelly copy was often not the one kept.
    #   * DACOS stores one snippet file per (sample, smell), so the SAME code
    #     appears once per smell it was annotated for, each row defining a
    #     different label. Keeping "first" discarded the other labels outright.
    #
    # Merging by max over each label takes the union: if any copy of this exact
    # code was annotated positive, the element is positive; if every copy is
    # NaN the cell stays undefined. Identical code should carry an identical
    # verdict, so disagreement is annotation noise -- and it is counted and
    # reported below rather than resolved silently.
    n_conflicts: Dict[str, int] = {}
    pos_before = {lab: int(np.nansum(df[lab].to_numpy(dtype=float))) for lab in labels}
    if getattr(cfg, "dedup_strategy", "merge") == "merge" and df["code_hash"].duplicated().any():
        grp = df.groupby("code_hash", sort=False)
        for lab in labels:
            span = grp[lab].agg(["min", "max"])
            # NaN-safe: a NaN span yields NaN, and NaN > 0 is False, so groups
            # that are entirely undefined are not miscounted as conflicting.
            n_conflicts[lab] = int(((span["max"] - span["min"]) > 0).sum())
        agg_map = {c: "first" for c in df.columns if c not in labels and c != "code_hash"}
        policy = getattr(cfg, "dedup_conflict_policy", "union")
        if policy == "union":
            agg_map.update({lab: "max" for lab in labels})   # pandas max skips NaN
        elif policy == "majority":
            # Most common value among the defined copies; a tie is genuinely
            # unresolvable, so it becomes undefined (NaN) rather than being
            # broken arbitrarily in whichever direction flatters the numbers.
            def _majority(col):
                v = col.dropna()
                if v.empty:
                    return np.nan
                pos = int((v == 1).sum())
                neg = int((v == 0).sum())
                if pos == neg:
                    return np.nan
                return 1.0 if pos > neg else 0.0
            agg_map.update({lab: _majority for lab in labels})
        elif policy == "drop":
            def _drop_conflicts(col):
                v = col.dropna()
                if v.empty or v.min() != v.max():
                    return np.nan
                return float(v.iloc[0])
            agg_map.update({lab: _drop_conflicts for lab in labels})
        elif policy == "separate":
            agg_map = None
        else:
            raise ValueError(f"unknown dedup_conflict_policy: {policy!r}")

        if agg_map is None:
            # Keep conflicting groups apart: merge only the groups that agree.
            conflicting = set()
            for lab in labels:
                span = grp[lab].agg(["min", "max"])
                conflicting |= set(span.index[(span["max"] - span["min"]) > 0])
            keep_apart = df[df["code_hash"].isin(conflicting)].copy()
            mergeable = df[~df["code_hash"].isin(conflicting)]
            am = {c: "first" for c in df.columns if c not in labels and c != "code_hash"}
            am.update({lab: "max" for lab in labels})
            df = pd.concat(
                [mergeable.groupby("code_hash", sort=False).agg(am).reset_index(),
                 keep_apart],
                ignore_index=True)
        else:
            df = grp.agg(agg_map).reset_index()
        print(f"[audit] duplicate conflict policy: {policy}")
    else:
        df = df.drop_duplicates(subset=["code_hash"], keep="first").copy()
    n_dup = before - len(df)
    pos_after = {lab: int(np.nansum(df[lab].to_numpy(dtype=float))) for lab in labels}

    df = assign_splits(df, cfg)

    # float, not int8: undefined cells are NaN and int8 cannot hold them.
    Y = df[labels].to_numpy(dtype=float)
    per_label = {
        split: {
            lab: int(np.nansum(df.loc[df["split"] == split, lab].to_numpy(dtype=float)))
            for lab in labels
        }
        for split in ("train", "val", "test")
    }
    per_defined = {
        split: {
            lab: int(df.loc[df["split"] == split, lab].notna().sum())
            for lab in labels
        }
        for split in ("train", "val", "test")
    }
    prevalence = {}
    for lab in labels:
        col = df[lab]
        defined = int(col.notna().sum())
        prevalence[lab] = float(np.nansum(col.to_numpy(dtype=float)) / defined) \
            if defined else 0.0
    # Cardinality counts positives per element over its DEFINED labels only.
    cardinality = float(np.nanmean(np.nansum(Y, axis=1))) if len(Y) else 0.0
    n_defined_per_row = np.isfinite(Y).sum(axis=1)
    density = float(np.mean(
        np.divide(np.nansum(Y, axis=1), np.maximum(n_defined_per_row, 1))
    )) if len(Y) else 0.0

    hashes = {s: set(df.loc[df["split"] == s, "code_hash"]) for s in ("train", "val", "test")}
    overlap = len(
        (hashes["train"] & hashes["test"])
        | (hashes["train"] & hashes["val"])
        | (hashes["val"] & hashes["test"])
    )

    # A project-wise split is only as strong as its project count. With one
    # project in a partition, "test performance" is performance on that single
    # project and the confidence interval understates the true uncertainty --
    # a reviewer will say so, and they will be right.
    warnings: List[str] = []
    sp = {s: int(df.loc[df["split"] == s, "project_id"].nunique())
          for s in ("train", "val", "test")}
    for split_name, k in sp.items():
        if k <= 1:
            warnings.append(
                f"{dataset}: {split_name} partition contains only {k} project(s). "
                f"Results on this partition describe that project, not the corpus. "
                f"Report this as a threat to validity."
            )
    if sum(sp.values()) < 6:
        warnings.append(
            f"{dataset}: only {int(df['project_id'].nunique())} projects total; "
            f"project-wise splitting is coarse and interval estimates will be wide."
        )
    for w in warnings:
        print(f"[audit] WARNING {w}")

    report = AuditReport(
        dataset=dataset,
        n_raw=n_raw,
        n_after_clean=len(df),
        n_dropped_short=n_short,
        n_dropped_duplicate=n_dup,
        n_projects=int(df["project_id"].nunique()),
        split_counts={s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
        split_projects={
            s: int(df.loc[df["split"] == s, "project_id"].nunique())
            for s in ("train", "val", "test")
        },
        label_positives=per_label,
        label_cardinality=cardinality,
        label_density=density,
        cross_split_hash_overlap=overlap,
        label_defined=per_defined,
        label_prevalence=prevalence,
        label_positives_before_dedup=pos_before,
        label_positives_after_dedup=pos_after,
        label_duplicate_conflicts=n_conflicts,
        split_warnings=warnings,
    )
    return df, report


def assign_splits(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Project-wise split. Projects are shuffled, then greedily packed into
    test/val/train so that partition sizes land near the requested fractions
    even when project sizes are very uneven."""
    rng = np.random.default_rng(cfg.split_seed)
    sizes = df.groupby("project_id").size().sort_values(ascending=False)
    projects = list(sizes.index)
    rng.shuffle(projects)

    total = len(df)
    targets = {
        "test": cfg.test_fraction * total,
        "val": cfg.val_fraction * total,
        "train": (1 - cfg.test_fraction - cfg.val_fraction) * total,
    }
    current = {k: 0 for k in targets}
    assignment: Dict[str, str] = {}
    # largest-first packing into the most under-filled partition
    for proj in sorted(projects, key=lambda p: -sizes[p]):
        deficit = {k: (targets[k] - current[k]) / max(targets[k], 1.0) for k in targets}
        pick = max(deficit, key=deficit.get)
        assignment[proj] = pick
        current[pick] += int(sizes[proj])

    df = df.copy()
    df["split"] = df["project_id"].map(assignment)
    return df


def load_dataset(cfg: Config, dataset: str) -> Tuple[pd.DataFrame, AuditReport]:
    if dataset == "smellycode":
        raw = load_smellycode(cfg)
        labels = SMELLYCODE_LABELS
    elif dataset == "dacos":
        raw = load_dacos(cfg)
        labels = DACOS_LABELS
    else:
        raise ValueError(dataset)

    df, report = clean_and_audit(raw, labels, cfg)

    if cfg.max_train_elements is not None:
        train = df[df["split"] == "train"]
        if len(train) > cfg.max_train_elements:
            keep = _stratified_subsample(train, labels, cfg.max_train_elements, cfg.split_seed)
            df = pd.concat([keep, df[df["split"] != "train"]], ignore_index=True)
            report.split_counts["train"] = int(len(keep))
            report.split_projects["train"] = int(keep["project_id"].nunique())

    # Cap val/test for time-budgeted profiles. This is a PLAIN RANDOM draw,
    # deliberately not the positives-first subsample used for training: test
    # precision, calibration and ECE are only interpretable at the corpus's
    # true positive rate, so oversampling positives here would silently
    # flatter every reported number.
    caps = {"val": cfg.max_eval_elements,
            "test": getattr(cfg, "max_test_elements", None)}
    if any(v is not None for v in caps.values()):
        rng = np.random.default_rng(cfg.split_seed + 1)
        kept_parts = [df[df["split"] == "train"]]
        for split in ("val", "test"):
            part = df[df["split"] == split]
            cap = caps[split]
            if cap is not None and len(part) > cap:
                idx = rng.choice(len(part), size=cap, replace=False)
                part = part.iloc[np.sort(idx)]
                report.split_counts[split] = int(len(part))
                report.split_projects[split] = int(part["project_id"].nunique())
            kept_parts.append(part)
        df = pd.concat(kept_parts, ignore_index=True)

        # A rare label can end up with too few test positives to estimate a
        # per-label F1 that means anything. Say so rather than emit a
        # confident-looking number resting on a handful of cases.
        for lab in labels:
            test_pos = int(np.nansum(
                df.loc[df["split"] == "test", lab].to_numpy(dtype=float)))
            if test_pos < 20:
                msg = (f"{report.dataset}: only {test_pos} test positives for "
                       f"{lab!r} after the eval cap. Its per-label F1 and "
                       f"threshold are unstable; widen max_eval_elements or "
                       f"report the label as underpowered.")
                report.split_warnings.append(msg)
                print(f"[audit] WARNING {msg}")
    return df, report


def _stratified_subsample(
    df: pd.DataFrame, labels: List[str], n: int, seed: int
) -> pd.DataFrame:
    """Keep every positive for rare labels, then fill with negatives.

    NaN (a label undefined at this element's granularity) must not poison the
    row sum: plain `.sum()` propagates NaN, so a row with e.g. [NaN, 1.0, NaN]
    would sum to NaN, `NaN > 0` is False, and a genuine positive would be
    invisible to the "keep every positive" rule below. `np.nansum` treats NaN
    as 0 for this row-level OR, not as a vote either way.
    """
    rng = np.random.default_rng(seed)
    Y = df[labels].to_numpy(dtype=float)
    positive_any = np.nansum(Y, axis=1) > 0
    pos_idx = np.flatnonzero(positive_any)
    neg_idx = np.flatnonzero(~positive_any)
    if len(pos_idx) >= n:
        chosen = rng.choice(pos_idx, size=n, replace=False)
    else:
        take_neg = min(len(neg_idx), n - len(pos_idx))
        chosen = np.concatenate([pos_idx, rng.choice(neg_idx, size=take_neg, replace=False)])
    return df.iloc[np.sort(chosen)].copy()


def save_audit(reports: List[AuditReport], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([r.to_dict() for r in reports], fh, indent=2)
