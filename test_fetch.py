"""Offline checks of the fetcher: skip/resume/verify logic, no network."""
import os, sys, hashlib, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmes_pipeline import fetch as F

ok = fail = 0
def check(c, m):
    global ok, fail
    if c: ok += 1; print("PASS ", m)
    else: fail += 1; print("FAIL ", m)

tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "a.bin")
open(p, "wb").write(b"hello world" * 100)
digest = hashlib.md5(open(p,"rb").read()).hexdigest()

check(F._md5(p) == digest, "md5 matches hashlib")
check(F._human(1536) == "1.5 KB", f"_human(1536)={F._human(1536)}")
check(F._human(5*1024**2).endswith("MB"), "_human MB")

# existing file + correct checksum -> skipped without touching the network
r = F._download("http://invalid.invalid/x", p, expect_size=os.path.getsize(p), expect_md5=digest)
check(r.skipped and r.verified, "correct file skipped, no network call")

# existing file + wrong checksum -> would re-download; with a dead URL it must raise
try:
    F._download("http://invalid.invalid/x", p, expect_md5="0"*32, retries=1)
    check(False, "bad checksum should trigger re-download and then fail")
except RuntimeError as e:
    check("failed after" in str(e), "bad checksum removes file and retries")

# no checksum published -> skip on size match alone
p2 = os.path.join(tmp, "b.bin"); open(p2,"wb").write(b"x"*50)
r2 = F._download("http://invalid.invalid/y", p2, expect_size=50)
check(r2.skipped and not r2.verified, "size-only skip when no checksum")

check(F.ZENODO_MD5["files.zip"] == "d38d4a2526123c66f6b30e871e50cd4c", "zenodo md5 pinned")
check(F.FIGSHARE_ARTICLE == 28519385, "figshare article id")
check("?download=1" in F.ZENODO_FILE, "zenodo url form")

class Cfg:
    dir_data = tmp; datasets = ["dacos"]
    smellycode_csv = ""; dacos_extended_sql = os.path.join(tmp,"e.sql")
    dacos_main_sql = ""; dacos_files_zip = os.path.join(tmp,"f.zip")
    dacos_variant = "extended"
open(Cfg.dacos_extended_sql,"w").write("x"); open(Cfg.dacos_files_zip,"w").write("x")
c = Cfg(); got = F.fetch_all(c)
check(got["dacos_sql"] == Cfg.dacos_extended_sql, "fetch_all reuses present files")


# ============================================================================
# Transient-5xx handling. Zenodo returns 502/503/504 from an overloaded
# gateway; those must be retried against alternate URL forms, not treated as
# a hard failure. A 404 by contrast is real and must fail fast.
# ============================================================================
import urllib.error
from unittest import mock

from cmes_pipeline.fetch import ZENODO_URL_FORMS, RETRYABLE_HTTP

check(504 in RETRYABLE_HTTP and 502 in RETRYABLE_HTTP and 503 in RETRYABLE_HTTP,
      f"5xx gateway errors are retryable ({sorted(RETRYABLE_HTTP)})")
check(404 not in RETRYABLE_HTTP and 403 not in RETRYABLE_HTTP,
      "404/403 are NOT retried")
check(len(ZENODO_URL_FORMS) >= 3, f"multiple Zenodo URL forms ({len(ZENODO_URL_FORMS)})")
check(any("api/records" in f for f in ZENODO_URL_FORMS),
      "the API content endpoint is among the forms")

_tmp2 = tempfile.mkdtemp()
_dest = os.path.join(_tmp2, "f.bin")
_payload = b"payload" * 500


class _Resp:
    status = 200
    headers = {"Content-Length": str(len(_payload))}
    def __init__(self): self._d = _payload
    def read(self, n=-1):
        d, self._d = self._d, b""
        return d
    def __enter__(self): return self
    def __exit__(self, *a): return False


_urls_tried = []


def _flaky(req, timeout=0):
    _urls_tried.append(req.full_url)
    if len(_urls_tried) < 3:                     # first two attempts 504
        raise urllib.error.HTTPError(req.full_url, 504, "Gateway Time-out", {}, None)
    return _Resp()


with mock.patch("urllib.request.urlopen", _flaky), mock.patch("time.sleep", lambda s: None):
    got = F._download(ZENODO_URL_FORMS[0].format(rec=7570428, name="f.bin"),
                      _dest, url_forms=[u.format(rec=7570428, name="f.bin")
                                        for u in ZENODO_URL_FORMS])
check(os.path.exists(_dest) and os.path.getsize(_dest) == len(_payload),
      f"recovered after two 504s ({os.path.getsize(_dest)} bytes)")
check(len(set(_urls_tried)) > 1,
      f"retries rotated through different URL forms ({len(set(_urls_tried))} distinct)")

# a 404 must fail immediately, not burn eight retries
_n_calls = []


def _always_404(req, timeout=0):
    _n_calls.append(1)
    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)


with mock.patch("urllib.request.urlopen", _always_404), mock.patch("time.sleep", lambda s: None):
    try:
        F._download("https://zenodo.org/x", os.path.join(_tmp2, "g.bin"))
        check(False, "404 should raise")
    except RuntimeError as e:
        check("not retryable" in str(e), f"404 fails fast: {e}")
check(len(_n_calls) == 1, f"404 tried exactly once (got {len(_n_calls)})")

print("\n" + "="*56); print(f"passed {ok}   failed {fail}"); print("="*56)
sys.exit(1 if fail else 0)
