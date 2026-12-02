#!/usr/bin/env python3
"""Derive the true smellPresented -> (smell, present/absent) mapping from the dump.

`sample.smells` names the smell and `sample.has_smell` states whether it is
present.  Cross-tabulating those against `entry.smellPresented` recovers the real
encoding instead of trusting a prose description.

    python diagnose_dacos_mapping.py --sql <DACOSExtended.sql>
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

import pandas as pd

from cmes_pipeline.data import parse_sql_dump
from cmes_pipeline.dacos_extended import SMELL_ID_MAP, _canon_smell


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", required=True)
    a = ap.parse_args()

    t = parse_sql_dump(a.sql)
    entry, sample = t["entry"], t["sample"]
    print(f"entry {len(entry):,} rows | sample {len(sample):,} rows\n")

    m = entry.merge(sample, left_on="sampleId", right_on="id",
                    how="inner", suffixes=("_e", "_s"))
    print(f"joined {len(m):,}\n")

    print("=" * 72)
    print("smellPresented value counts")
    print("=" * 72)
    print(m["smellPresented"].value_counts().sort_index().to_string(), "\n")

    for col in ("smells", "has_smell", "is_class"):
        if col in m.columns:
            print(f"--- {col} ---")
            print(m[col].value_counts(dropna=False).head(12).to_string(), "\n")

    print("=" * 72)
    print("smellPresented  x  smells")
    print("=" * 72)
    print(pd.crosstab(m["smellPresented"], m["smells"]).to_string(), "\n")

    print("=" * 72)
    print("smellPresented  x  has_smell")
    print("=" * 72)
    ct = pd.crosstab(m["smellPresented"], m["has_smell"])
    print(ct.to_string(), "\n")

    print("=" * 72)
    print("smellPresented  x  is_class")
    print("=" * 72)
    print(pd.crosstab(m["smellPresented"], m["is_class"]).to_string(), "\n")

    # ---- derive the mapping empirically -------------------------------
    print("=" * 72)
    print("EMPIRICAL MAPPING  (majority smells / has_smell per smellPresented)")
    print("=" * 72)
    derived = {}
    for sid, grp in m.groupby("smellPresented"):
        smell = Counter(grp["smells"].dropna()).most_common(1)
        hs = Counter(pd.to_numeric(grp.get("has_smell"), errors="coerce").dropna()
                     ).most_common(1)
        name = smell[0][0] if smell else "?"
        purity = smell[0][1] / len(grp) if smell else 0.0
        val = int(hs[0][0]) if hs else -1
        vpur = hs[0][1] / len(grp) if hs else 0.0
        canon = _canon_smell(name)
        derived[int(sid)] = (canon or name, val)
        print(f"  {int(sid)}: {str(name)[:34]:34s} ({purity:5.1%})  "
              f"has_smell={val} ({vpur:5.1%})  -> ({canon}, {val})")

    print("\n" + "=" * 72)
    print("COMPARISON WITH SMELL_ID_MAP IN dacos_extended.py")
    print("=" * 72)
    bad = 0
    for sid in sorted(set(derived) | set(SMELL_ID_MAP)):
        cur = SMELL_ID_MAP.get(sid)
        new = derived.get(sid)
        flag = "OK " if cur == new else "DIFF"
        if cur != new:
            bad += 1
        print(f"  {flag}  {sid}: current={cur}   empirical={new}")

    if bad:
        print(f"\n{bad} entries differ.  Replace SMELL_ID_MAP with:\n")
        print("SMELL_ID_MAP = {")
        for sid in sorted(derived):
            lab, v = derived[sid]
            print(f'    {sid}: ({lab!r}, {v}),')
        print("}")
    else:
        print("\nSMELL_ID_MAP matches the data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
