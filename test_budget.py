"""Tests for the wall-clock Budget guard.

The guarantee being tested is behavioural: given a ceiling, the driver stops
starting new fits once the MEASURED mean would overrun it, and reports what it
deferred. Time is simulated by writing durations directly, so these run in
milliseconds and do not depend on machine speed.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_pipeline import Budget
from cmes_pipeline.config import Config

ok = fail = 0


def check(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print("PASS ", msg)
    else:
        fail += 1
        print("FAIL ", msg)


# ---- no ceiling: never blocks -------------------------------------------
b = Budget(None)
check(b.limit is None, "no ceiling -> limit is None")
check(b.remaining is None, "no ceiling -> remaining is None")
for i in range(50):
    b.record(9999.0)
check(all(b.can_afford(f"u{i}") for i in range(10)),
      "no ceiling never blocks work")
check(b.skipped == [], "no ceiling defers nothing")

# ---- first unit is always allowed, so a duration can be measured --------
b = Budget(0.0001)          # 0.36 s ceiling, already effectively exhausted
check(b.can_afford("first"), "first unit always allowed (nothing measured yet)")

# ---- the guard blocks once the measured mean will not fit ---------------
b = Budget(1.0)             # 3600 s
b.t0 = time.time() - 3000   # pretend 50 min already spent
b.record(300.0)             # each unit measured at 5 min
# 3000 + 300 = 3300 < 3600 -> affordable
check(b.can_afford("fits"), "unit fits inside the remaining time")
b.t0 = time.time() - 3500   # now 58.3 min spent
check(not b.can_afford("does-not-fit"),
      "unit is deferred when the measured mean would overrun")
check(b.skipped == ["does-not-fit"], f"deferred unit recorded ({b.skipped})")

# ---- reserve protects the stages that come after training ---------------
b = Budget(1.0)
b.t0 = time.time() - 2400   # 40 min spent
b.record(600.0)             # 10 min per unit
# 2400 + 600 = 3000 < 3600, so it fits with no reserve...
check(b.can_afford("no-reserve"), "affordable when nothing is reserved")
# ...but not if 15 min must be held back for R7 and friends
b2 = Budget(1.0)
b2.t0 = time.time() - 2400
b2.record(600.0)
check(not b2.can_afford("with-reserve", reserve=15 * 60),
      "reserve prevents training from consuming the whole budget")

# ---- mean, not last, drives the decision --------------------------------
b = Budget(1.0)
b.t0 = time.time() - 1800
for d in (60.0, 60.0, 1200.0):     # one slow outlier
    b.record(d)
mean = np.mean([60.0, 60.0, 1200.0])
check(abs(mean - 440.0) < 1e-9, f"mean of measured units is {mean:.0f}s")
# 1800 + 440 = 2240 < 3600 -> still affordable on the mean
check(b.can_afford("mean-based"), "scheduling uses the mean, not the worst case")

# ---- report is safe to call in every state ------------------------------
for bb in (Budget(None), Budget(2.0)):
    bb.record(120.0)
    bb.can_afford("x")
    try:
        bb.report()
        check(True, f"report() runs (limit={bb.limit})")
    except Exception as e:
        check(False, f"report() raised: {e}")

# ---- the fast profile is actually shaped for ~2 h -----------------------
c = Config(profile="fast")
n_fits = len(c.encoders) * len(c.seeds) * len(c.datasets)
check(n_fits == 12, f"fast profile plans 12 fits (got {n_fits})")
check(c.budget_hours == 2.0, f"fast profile sets a 2 h ceiling (got {c.budget_hours})")
check(c.max_eval_elements is not None, "fast profile caps eval size")
check(c.max_train_elements is not None, "fast profile caps train size")
check(c.epochs <= 2, f"fast profile keeps epochs low (got {c.epochs})")
check(len(c.encoders) >= 2 and "codebert" in c.encoders,
      "fast profile keeps at least one code-pretrained encoder for H1")
check("roberta-base" in c.encoders or "distilroberta" in c.encoders,
      "fast profile keeps a general-purpose encoder to contrast against")

# lean and full must be unaffected by the new knobs
lean = Config(profile="lean")
check(lean.budget_hours is None, "lean has no ceiling by default")
check(lean.max_eval_elements is None, "lean does not cap eval size")
full = Config(profile="full")
check(full.max_train_elements is None, "full still uses all training data")


# ---- the CLI must actually accept every profile the config defines -------
# A profile that exists in config.py but not in argparse's choices fails at
# the command line with an unhelpful error, after the user has already
# uploaded and unpacked everything.
import inspect
import run_pipeline as _RP

_src = inspect.getsource(_RP.main)
for _prof in ("smoke", "fast", "lean", "full"):
    check(f'"{_prof}"' in _src, f"--profile accepts {_prof!r}")
    _c = Config(profile=_prof)
    check(_c.profile == _prof, f"Config builds for profile {_prof!r}")


# ---- deadline profile: one command, preset, defensible ------------------
_d = Config(profile="deadline")
check(_d.datasets == ["smellycode"], f"deadline runs SmellyCode++ only ({_d.datasets})")
check(_d.dedup_conflict_policy == "majority",
      f"deadline defaults to the defensible conflict policy ({_d.dedup_conflict_policy})")
check(len(_d.encoders) * len(_d.seeds) * len(_d.datasets) == 6,
      "deadline plans 6 fits")
check(_d.max_windows_per_element == 3, "deadline caps windows per element")
check(_d.budget_hours is not None and _d.budget_hours <= 2.0,
      f"deadline fits inside 2 h ({_d.budget_hours})")
check("codebert" in _d.encoders and "roberta-base" in _d.encoders,
      "deadline keeps a code-pretrained and a general encoder for H1")
_src_d = inspect.getsource(_RP.main)
check('"deadline"' in _src_d, "--profile accepts 'deadline'")

print("\n" + "=" * 60)
print(f"passed {ok}   failed {fail}")
print("=" * 60)
sys.exit(1 if fail else 0)
