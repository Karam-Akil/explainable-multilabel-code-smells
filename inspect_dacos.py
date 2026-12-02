"""Print the real schema of the DACOS dumps.

Run this before trusting any DACOS loader.  It prints columns, dtypes, a few rows,
and the distinct values of the low-cardinality columns, which is what determines
how `entry` encodes a smell verdict.

    python inspect_dacos.py --sql /path/DACOSExtended.sql --zip /path/files.zip
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from cmes_pipeline.data import parse_sql_dump


def show(name: str, df: pd.DataFrame, n: int = 4) -> None:
    print(f"\n{'=' * 70}\nTABLE {name}   rows={len(df):,}  cols={len(df.columns)}\n{'=' * 70}")
    print("columns:", list(df.columns))
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.max_colwidth", 42):
        print(df.head(n).to_string())

    for c in df.columns:
        try:
            u = df[c].dropna().unique()
        except Exception:
            continue
        if 0 < len(u) <= 25:
            vals = sorted(u.tolist(), key=str)[:25]
            print(f"  distinct {c!r} ({len(u)}): {vals}")
        elif len(u) and str(df[c].dtype) != "object":
            try:
                print(f"  range    {c!r}: {df[c].min()} .. {df[c].max()}")
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", required=True)
    ap.add_argument("--zip", default="")
    ap.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()

    tables = parse_sql_dump(a.sql)
    print("tables:", {t: len(d) for t, d in tables.items()})
    for name, df in tables.items():
        show(name, df, a.rows)

    # How entry relates to sample decides the join.
    if "entry" in tables and "sample" in tables:
        e, s = tables["entry"], tables["sample"]
        ecol = next((c for c in e.columns if c.lower() in
                     ("sampleid", "sample_id")), None)
        scol = next((c for c in s.columns if c.lower() == "id"), None)
        if ecol and scol:
            hit = e[ecol].isin(set(s[scol])).mean()
            print(f"\nJOIN entry.{ecol} -> sample.{scol}: "
                  f"{hit:.1%} of entries resolve  "
                  f"({e[ecol].nunique():,} distinct sampleIds, {len(s):,} samples)")

    if a.zip:
        import zipfile
        z = zipfile.ZipFile(a.zip)
        names = z.namelist()
        print(f"\nfiles.zip: {len(names):,} entries")
        for n in names[:8]:
            print("   ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
