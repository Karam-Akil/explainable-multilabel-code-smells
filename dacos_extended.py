"""DACOSX loader: join `entry` to `sample`, resolve source from files.zip.

Real DACOSExtended schema (confirmed against the Zenodo dump):

    entry  (207,605)  id, sampleId, positiveAnnotations, negativeAnnotations,
                      smellPresented
    sample ( 99,387)  the annotated element
    class_metrics (14,458)   method_metrics (110,982)

`entry` carries no file reference, so element identity comes from `sample`.
The verdict comes from `smellPresented` if it encodes one, else from the vote
counts.  Every detection is printed, because a silent mis-detection produces
labels that look plausible and are wrong.
"""
from __future__ import annotations

import os
import re
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

MA, LPL, CM = "Multifaceted Abstraction", "Long Parameter List", "Complex Method"

GRANULARITY: Dict[str, str] = {MA: "class", LPL: "method", CM: "method"}

SMELL_ID_MAP: Dict[int, Tuple[str, int]] = {
    1: (MA, 1), 4: (MA, 0),
    2: (LPL, 1), 5: (LPL, 0),
    3: (CM, 1), 6: (CM, 0),
}

_ALIASES = {
    MA: ("multifaceted", "multifactedabstraction", "multifacetedabstraction",
         "multifaceted abstraction", "ma"),
    LPL: ("longparameterlist", "long parameter list", "lpl", "long parameter"),
    CM: ("complexmethod", "complex method", "cm"),
}


def _canon_smell(v) -> Optional[str]:
    s = str(v).strip().lower().replace("_", " ")
    for canon, alts in _ALIASES.items():
        if s == canon.lower() or s in alts or s.replace(" ", "") in alts:
            return canon
    return None


def _pick(cols: Dict[str, str], *cands) -> Optional[str]:
    for c in cands:
        if c in cols:
            return cols[c]
    return None


class SourceArchive:
    """Index over files.zip; resolves by full path, basename, then stem."""

    def __init__(self, zip_path: str):
        if not os.path.exists(zip_path):
            raise FileNotFoundError(
                f"files.zip not found at {zip_path!r}.  Download it from "
                "https://zenodo.org/records/7570428 - the SQL dumps hold no source."
            )
        self.zf = zipfile.ZipFile(zip_path)
        self._by_path: Dict[str, str] = {}
        self._by_base: Dict[str, str] = {}
        self._by_stem: Dict[str, str] = {}
        for n in self.zf.namelist():
            if n.endswith("/"):
                continue
            norm = n.replace("\\", "/").lower()
            self._by_path.setdefault(norm, n)
            base = os.path.basename(norm)
            self._by_base.setdefault(base, n)
            self._by_stem.setdefault(os.path.splitext(base)[0], n)

    def get(self, ref) -> Optional[str]:
        if ref is None or (isinstance(ref, float) and np.isnan(ref)):
            return None
        ref = str(ref).replace("\\", "/").strip()
        if not ref or ref.lower() == "nan":
            return None
        base = os.path.basename(ref).lower()
        stem = os.path.splitext(base)[0]
        for tbl, key in ((self._by_path, ref.lower()),
                         (self._by_base, base),
                         (self._by_stem, stem),
                         (self._by_stem, ref.lower())):
            hit = tbl.get(key)
            if hit:
                try:
                    return self.zf.read(hit).decode("utf-8", errors="replace")
                except KeyError:
                    continue
        return None

    def __len__(self) -> int:
        return len(self._by_path)


def _extract_method(source: str, method_name) -> Optional[str]:
    """Brace-matched extraction of a named Java method."""
    if not source or method_name is None:
        return None
    name = str(method_name).strip()
    if not name or name.lower() == "nan":
        return None
    m = re.search(r"[\w<>\[\],\s]+\b" + re.escape(name) + r"\s*\(", source, re.M)
    if not m:
        return None
    start = source.rfind("\n", 0, m.start()) + 1
    i = source.find("{", m.end())
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(source)):
        if source[j] == "{":
            depth += 1
        elif source[j] == "}":
            depth -= 1
            if depth == 0:
                return source[start:j + 1]
    return None


def _verdicts(entry: pd.DataFrame, vote_threshold: float) -> pd.DataFrame:
    """sampleId / label / value, from whatever `entry` actually encodes."""
    cols = {c.lower(): c for c in entry.columns}
    c_sid = _pick(cols, "sampleid", "sample_id", "sample")
    c_smell = _pick(cols, "smellpresented", "smell_id", "smellid", "smell")
    c_pos = _pick(cols, "positiveannotations", "positive_annotations", "positive")
    c_neg = _pick(cols, "negativeannotations", "negative_annotations", "negative")

    if c_sid is None:
        raise RuntimeError(
            f"`entry` has no sample reference.  Columns: {list(entry.columns)}.\n"
            "Run inspect_dacos.py and send the output."
        )

    out = pd.DataFrame({"sampleId": entry[c_sid].values})
    out["label"] = None
    out["value"] = np.nan

    if c_smell is not None:
        vals = pd.Series(entry[c_smell]).dropna().unique()
        numeric = pd.to_numeric(entry[c_smell], errors="coerce")
        as_ids = set(numeric.dropna().astype(int).unique())

        if as_ids and as_ids <= set(SMELL_ID_MAP) and len(as_ids) > 2:
            print(f"[dacos] '{c_smell}' holds smell ids {sorted(as_ids)} "
                  "-> documented 1-6 present/absent encoding")
            lab, val = [], []
            for v in numeric:
                m = SMELL_ID_MAP.get(int(v)) if pd.notna(v) else None
                lab.append(m[0] if m else None)
                val.append(float(m[1]) if m else np.nan)
            out["label"], out["value"] = lab, val
            return out.dropna(subset=["label"])

        named = {v: _canon_smell(v) for v in vals}
        if named and all(named.values()):
            print(f"[dacos] '{c_smell}' holds smell names {sorted(map(str, vals))}")
            out["label"] = pd.Series(entry[c_smell]).map(_canon_smell).values
        elif as_ids and as_ids <= {0, 1}:
            # In DACOS a detector proposes a sample and humans then agree or
            # disagree, so a 0/1 flag here is almost certainly "the tool flagged
            # it", NOT the human verdict.  Using it as the label would invert
            # every case the annotators overruled.  Votes take precedence; the
            # flag is only a fallback when no vote counts exist.
            if c_pos is not None and c_neg is not None:
                print(f"[dacos] '{c_smell}' is a 0/1 flag; using annotation votes "
                      "as the verdict instead (the flag is the detector's "
                      "proposal, not the human judgement)")
            else:
                print(f"[dacos] WARNING '{c_smell}' is a 0/1 flag and there are no "
                      "vote columns; using the flag as the verdict.  Confirm this "
                      "is the human label and not the detector's proposal.")
                out["value"] = numeric.astype(float).values
        else:
            print(f"[dacos] '{c_smell}' unrecognised; values: "
                  f"{sorted(map(str, vals))[:10]}")

    if out["value"].isna().all():
        if c_pos is None or c_neg is None:
            raise RuntimeError(
                f"Cannot derive a verdict from `entry`.  Columns: {list(entry.columns)}"
            )
        pos = pd.to_numeric(entry[c_pos], errors="coerce").fillna(0).values
        neg = pd.to_numeric(entry[c_neg], errors="coerce").fillna(0).values
        total = pos + neg
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(total > 0, pos / np.where(total == 0, np.nan, total), np.nan)
        out["value"] = np.where(total > 0, (frac >= vote_threshold).astype(float), np.nan)
        out["n_annotations"] = total
        ann = total > 0
        if ann.any():
            unan = float(np.mean((pos[ann] == 0) | (neg[ann] == 0)))
            print(f"[dacos] verdict from votes at threshold {vote_threshold:g}: "
                  f"{int(ann.sum()):,} annotated, median "
                  f"{np.median(total[ann]):.0f} annotations, {unan:.1%} unanimous")
    return out


def _sample_columns(sample: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols = {c.lower(): c for c in sample.columns}
    return {
        "id": _pick(cols, "id", "sampleid", "sample_id"),
        # DACOS names this `path_to_file`, and it points at a per-sample snippet
        # file inside files.zip - not at the whole original source file.
        "file": _pick(cols, "path_to_file", "pathtofile", "filepath", "file_path",
                      "path", "file", "filename", "file_name", "sourcefile",
                      "source_file", "url"),
        "cls": _pick(cols, "classname", "class_name", "class", "typename"),
        "method": _pick(cols, "methodname", "method_name", "method", "function"),
        "proj": _pick(cols, "project", "projectname", "project_name", "repository",
                      "repo", "reponame"),
        "smell": _pick(cols, "smell", "smells", "smellname", "smell_name",
                       "smelltype", "smell_type", "smellid", "smell_id"),
        "code": _pick(cols, "code", "snippet", "source", "text", "content",
                      "codesnippet", "code_snippet"),
        # `is_class` states the granularity directly, which beats inferring it
        # from the label.
        "is_class": _pick(cols, "is_class", "isclass"),
        "has_smell": _pick(cols, "has_smell", "hassmell"),
    }


def _validate_mapping(merged: pd.DataFrame, sc: Dict[str, Optional[str]]) -> None:
    """Cross-check the decoded (label, value) against sample.smells / has_smell.

    `smellPresented` is decoded with the documented 1-6 table, but that table was
    taken from a prose description rather than a schema.  `sample.smells` names
    the smell and `sample.has_smell` states whether it is present, so the two
    must agree.  Disagreement means the decoding is wrong and every label is
    suspect - which is far better found here than after a week of GPU time.
    """
    if "label" not in merged.columns or merged["label"].isna().all():
        return

    print("\n[dacos] --- label mapping cross-check ---")
    checked = False

    if sc.get("smell"):
        ind = merged[sc["smell"]].map(_canon_smell)
        both = merged["label"].notna() & ind.notna()
        if both.any():
            checked = True
            agree = float((merged.loc[both, "label"] == ind[both]).mean())
            print(f"  smell name agrees with decoded label: {agree:.1%} "
                  f"of {int(both.sum()):,}")
            if agree < 0.95:
                print("  MISMATCH: sample.smells disagrees with the smellPresented "
                      "decoding.  Cross-tab:")
                print(pd.crosstab(merged.loc[both, "label"], ind[both]).to_string())
                print("  -> the 1-6 table in SMELL_ID_MAP is wrong for this dump.")
        else:
            # Silence here would be the worst outcome: it reads as "checked and
            # fine" when nothing was actually compared. Show the raw values so
            # the alias table can be extended.
            vals = pd.Series(merged[sc["smell"]]).dropna().unique()[:12]
            print(f"  COULD NOT CHECK against sample.{sc['smell']}: none of its "
                  f"values match a known smell name.")
            print(f"    values seen: {[str(v)[:40] for v in vals]}")
            print(f"    expected something matching: {MA!r}, {LPL!r}, {CM!r}")

    if sc.get("has_smell") and "value" in merged.columns:
        hs = pd.to_numeric(merged[sc["has_smell"]], errors="coerce")
        both = hs.notna() & merged["value"].notna()
        if both.any():
            checked = True
            agree = float((hs[both] == merged.loc[both, "value"]).mean())
            print(f"  has_smell agrees with decoded present/absent: {agree:.1%} "
                  f"of {int(both.sum()):,}")
            if agree < 0.95:
                print("  MISMATCH: sample.has_smell disagrees with the decoded "
                      "verdict.  Cross-tab (rows=decoded, cols=has_smell):")
                print(pd.crosstab(merged.loc[both, "value"], hs[both]).to_string())
                if agree < 0.20:
                    print("  -> agreement this low means present/absent is "
                          "INVERTED in SMELL_ID_MAP.")
        else:
            vals = pd.Series(merged[sc["has_smell"]]).dropna().unique()[:12]
            print(f"  COULD NOT CHECK against sample.{sc['has_smell']}: not "
                  f"numeric 0/1.")
            print(f"    values seen: {[str(v)[:20] for v in vals]}")

    if not checked:
        print("  NOTHING WAS VERIFIED. The labels rest entirely on the assumed "
              "1-6 smellPresented decoding, which came from a prose description "
              "and not from a schema. Run diagnose_dacos_mapping.py and confirm "
              "before reporting any DACOS result.")
    print("[dacos] --- end cross-check ---\n")


def _project_from_path(path) -> str:
    parts = str(path).replace("\\", "/").strip("/").split("/")
    return parts[0] if parts and parts[0] else "unknown_project"


def build_dacos_extended(
    tables: Dict[str, pd.DataFrame],
    archive: SourceArchive,
    labels: List[str],
    vote_threshold: float = 0.5,
) -> pd.DataFrame:
    lower = {k.lower(): k for k in tables}
    if "entry" not in lower:
        raise RuntimeError(f"No `entry` table.  Found: {sorted(tables)}")
    entry = tables[lower["entry"]]
    if "sample" not in lower:
        raise RuntimeError(
            f"No `sample` table; `entry` alone has no file reference.  "
            f"Found: {sorted(tables)}"
        )
    sample = tables[lower["sample"]]

    v = _verdicts(entry, vote_threshold)
    sc = _sample_columns(sample)
    print(f"[dacos] sample columns detected: "
          f"{ {k: c for k, c in sc.items() if c} }")

    if sc["id"] is None:
        raise RuntimeError(f"`sample` has no id column.  Columns: {list(sample.columns)}")
    if sc["file"] is None and sc["code"] is None:
        raise RuntimeError(
            "`sample` has neither a file reference nor inline code.\n"
            f"  columns present: {list(sample.columns)}\n"
            "  looked for file: path_to_file, filepath, file_path, path, file, "
            "filename, sourcefile, url\n"
            "  looked for code: code, snippet, source, text, content\n"
            "Run inspect_dacos.py and send the output."
        )

    keep = sorted({c for c in sc.values() if c})
    right = sample[keep].rename(columns={sc["id"]: "sampleId"})
    merged = v.merge(right, on="sampleId", how="inner")
    print(f"[dacos] joined {len(merged):,} of {len(v):,} entries to sample")
    if merged.empty:
        raise RuntimeError("entry.sampleId matched no sample.id - check the dump.")

    _validate_mapping(merged, sc)

    if merged["label"].isna().all():
        if sc["smell"] is None:
            raise RuntimeError(
                "Neither `entry` nor `sample` identifies the smell type.  "
                "Run inspect_dacos.py and send the output."
            )
        merged["label"] = merged[sc["smell"]].map(_canon_smell)
        got = merged["label"].notna().mean()
        print(f"[dacos] smell type from sample.{sc['smell']}: {got:.1%} recognised")
    merged = merged.dropna(subset=["label", "value"])
    if merged.empty:
        raise RuntimeError("No entries survived label/verdict resolution.")

    if sc["is_class"] is not None:
        print(f"[dacos] granularity from sample.{sc['is_class']}")
    if sc["method"] is None and sc["code"] is None:
        print("[dacos] no method-name column; treating each path_to_file as the "
              "sample snippet itself (no method extraction)")

    rows, misses, gran_conflict = [], 0, 0
    for r in merged.to_dict("records"):
        label = r["label"]
        gran = GRANULARITY.get(label, "method")
        if sc["is_class"] is not None:
            flag = r.get(sc["is_class"])
            if flag is not None and str(flag).lower() not in ("none", "nan", ""):
                declared = "class" if str(flag).strip() in ("1", "True", "true") else "method"
                if declared != gran:
                    gran_conflict += 1
                gran = declared

        code = r.get(sc["code"]) if sc["code"] else None
        if code is None or (isinstance(code, float) and np.isnan(code)) or not str(code).strip():
            source = archive.get(r.get(sc["file"])) if sc["file"] else None
            if source is None:
                misses += 1
                continue
            # When `sample` carries a method name the archive holds whole source
            # files, so the named method has to be cut out.  DACOS instead stores
            # one snippet file per sample, so the file content IS the element.
            if gran == "method" and sc["method"] and r.get(sc["method"]):
                code = _extract_method(source, r.get(sc["method"])) or source
            else:
                code = source

        rec = {
            "sample_id": str(r["sampleId"]),
            "project_id": (str(r[sc["proj"]]) if sc["proj"] and r.get(sc["proj"]) is not None
                           and str(r.get(sc["proj"])) != "nan"
                           else _project_from_path(r.get(sc["file"], ""))),
            "code": str(code),
            "granularity": gran,
            "file_path": str(r.get(sc["file"], "")) if sc["file"] else "",
            "class_name": str(r.get(sc["cls"], "")) if sc["cls"] else "",
            "method_name": str(r.get(sc["method"], "")) if sc["method"] else "",
        }
        for lb in labels:
            rec[lb] = np.nan
        rec[label] = float(r["value"])
        rows.append(rec)

    if gran_conflict:
        print(f"[dacos] NOTE {gran_conflict:,} samples where sample.is_class "
              "disagrees with the label's usual granularity; is_class wins")
    if misses:
        print(f"[dacos] {misses:,} entries had no resolvable source")
    if not rows:
        raise RuntimeError(
            "No DACOS entries resolved to source.  File references in `sample` do "
            "not match files.zip - run inspect_dacos.py and compare the two."
        )

    df = pd.DataFrame(rows)
    df["dataset"] = "dacos"
    key = ["file_path", "class_name", "method_name", "granularity"]
    agg = {lb: "max" for lb in labels}
    agg.update({"code": "first", "project_id": "first", "sample_id": "first",
                "dataset": "first"})
    df = df.groupby(key, as_index=False).agg(agg)

    print(f"[dacos] {len(df):,} elements, {df['project_id'].nunique():,} projects")
    for lb in labels:
        known = int(df[lb].notna().sum())
        pos = int((df[lb] == 1).sum())
        print(f"   {lb:26s} labelled={known:>7,}  positive={pos:>6,} "
              f"({pos / max(known, 1):.3f})")
    return df


def granularity_mask(df: pd.DataFrame, labels: List[str]) -> np.ndarray:
    """(element, label) pairs carrying a real verdict.

    Loss and metrics must both honour this.  Scoring an undefined cell as a true
    negative inflates every aggregate on the dataset.
    """
    return df[labels].notna().to_numpy()
