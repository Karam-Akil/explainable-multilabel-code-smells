#!/usr/bin/env python3
"""Run every offline test module.  No GPU, no network."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = ["test_offline.py", "test_dacos_loader.py", "test_fetch.py",
           "test_audit.py", "test_nan_masking.py", "test_masked_loss_math.py",
           "test_budget.py", "test_integration_r456.py"]

total_fail = 0
for m in MODULES:
    print(f"\n{'#' * 70}\n# {m}\n{'#' * 70}")
    r = subprocess.run([sys.executable, os.path.join(HERE, m)],
                       cwd=os.path.dirname(HERE))
    total_fail += (r.returncode != 0)

print(f"\n{'=' * 70}")
print("ALL TEST MODULES PASSED" if not total_fail
      else f"{total_fail} TEST MODULE(S) FAILED")
print("=" * 70)
sys.exit(1 if total_fail else 0)
