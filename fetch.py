"""Stage R0: fetch every dataset into the working directory.

Downloads run on the machine executing this file.  On Colab that is Google's
network, so a slow local connection is irrelevant.

Sources
    SmellyCode++   Figshare article 28519385, via the public API.  The article
                   web page has bot detection; the API does not.
    DACOS/DACOSX   Zenodo record 7570428, CC-BY-4.0, no authentication.

Everything is idempotent and resumable: a file whose size and checksum already
match is skipped, and a partial download is continued rather than restarted.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

FIGSHARE_ARTICLE = 28519385
FIGSHARE_API = "https://api.figshare.com/v2/articles/{}"

ZENODO_RECORD = 7570428
# Zenodo serves the same file under several URL forms, and they do not fail
# together: the API content endpoint frequently works while the pretty
# /records/ URL is returning 502/503/504 from an overloaded gateway. Attempts
# rotate through these rather than hammering one form.
ZENODO_URL_FORMS = [
    "https://zenodo.org/api/records/{rec}/files/{name}/content",
    "https://zenodo.org/records/{rec}/files/{name}?download=1",
    "https://zenodo.org/record/{rec}/files/{name}?download=1",
]
ZENODO_FILE = ZENODO_URL_FORMS[1]   # kept for callers that expect one string

# 5xx from a busy repository is transient and can persist for minutes, so the
# backoff goes long rather than giving up after a handful of quick retries.
RETRYABLE_HTTP = {500, 502, 503, 504, 408, 429}

# From the Zenodo record.  Verified after download; a mismatch means corruption.
ZENODO_MD5: Dict[str, str] = {
    "DACOSExtended.sql": "081b9725362b34a78e18de303aa35fb2",
    "files.zip": "d38d4a2526123c66f6b30e871e50cd4c",
    "DACOSMain.sql": "",          # only needed for dacos_variant="main"
}

USER_AGENT = "cmes-pipeline/1.0 (research; +https://zenodo.org/records/7570428)"


@dataclass
class Fetched:
    name: str
    path: str
    size: int
    md5: Optional[str]
    verified: bool
    skipped: bool


# --------------------------------------------------------------------------
def _md5(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _download(url: str, dest: str, expect_size: int = 0,
              expect_md5: str = "", retries: int = 8,
              url_forms: Optional[List[str]] = None) -> Fetched:
    """Resumable download with HTTP Range, then checksum verification."""
    name = os.path.basename(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)

    if os.path.exists(dest):
        have = os.path.getsize(dest)
        size_ok = (not expect_size) or have == expect_size
        if size_ok:
            if expect_md5:
                if _md5(dest) == expect_md5:
                    print(f"  [skip] {name}  {_human(have)}  checksum ok")
                    return Fetched(name, dest, have, expect_md5, True, True)
                print(f"  [redo] {name} checksum mismatch, re-downloading")
                os.remove(dest)
            else:
                print(f"  [skip] {name}  {_human(have)}  (no checksum published)")
                return Fetched(name, dest, have, None, False, True)

    part = dest + ".part"
    last_err: Optional[Exception] = None

    forms = url_forms or [url]
    for attempt in range(1, retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if expect_size and have == expect_size:
            break
        # Rotate URL forms so a single failing endpoint does not sink the run.
        this_url = forms[(attempt - 1) % len(forms)]
        req = urllib.request.Request(this_url, headers={"User-Agent": USER_AGENT})
        if have:
            req.add_header("Range", f"bytes={have}-")
            print(f"  [resume] {name} from {_human(have)} (attempt {attempt})")
        else:
            print(f"  [get] {name} (attempt {attempt})")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                mode = "ab" if (have and resp.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                total = int(resp.headers.get("Content-Length", 0)) + have
                done, t0, tick = have, time.time(), time.time()
                with open(part, mode) as fh:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        if time.time() - tick > 5:
                            tick = time.time()
                            rate = (done - have) / max(time.time() - t0, 1e-6)
                            pct = f"{100 * done / total:5.1f}% " if total else ""
                            print(f"      {pct}{_human(done)} @ {_human(rate)}/s",
                                  flush=True)
            break
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 416 and have:
                # The server rejected our Range: the partial file is already
                # complete or the server cannot resume. Start clean once.
                print("      range rejected; restarting this file from zero")
                try:
                    os.remove(part)
                except OSError:
                    pass
                continue
            if e.code not in RETRYABLE_HTTP:
                raise RuntimeError(
                    f"{name}: HTTP {e.code} from {this_url} - not retryable. {e}"
                ) from e
            wait = min(15 * attempt, 90)
            print(f"      HTTP {e.code} (Zenodo side, transient); "
                  f"retry {attempt}/{retries} in {wait}s"
                  + (f", resuming from {_human(have)}" if have else ""))
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last_err = e
            wait = min(2 ** attempt, 60)
            print(f"      interrupted ({e}); retry {attempt}/{retries} in {wait}s")
            time.sleep(wait)
    else:
        raise RuntimeError(
            f"{name}: download failed after {retries} attempts: {last_err}\n"
            f"  Zenodo was returning errors, not your connection.\n"
            f"  Partial data is kept at {part} and WILL be resumed - just "
            f"re-run the same command.\n"
            f"  If it persists, check https://zenodo.org/records/{ZENODO_RECORD} "
            f"in a browser, or download {name} manually into the data dir."
        )

    if not os.path.exists(part):
        raise RuntimeError(f"{name}: nothing downloaded")

    shutil.move(part, dest)
    size = os.path.getsize(dest)

    verified = False
    got_md5 = None
    if expect_md5:
        got_md5 = _md5(dest)
        verified = got_md5 == expect_md5
        if not verified:
            raise RuntimeError(
                f"{name}: checksum mismatch (got {got_md5}, expected {expect_md5}). "
                "The file is corrupt or truncated; delete it and retry."
            )
    if expect_size and size != expect_size:
        raise RuntimeError(
            f"{name}: size {size} != expected {expect_size}; download incomplete."
        )
    print(f"  [ok] {name}  {_human(size)}" + ("  checksum verified" if verified else ""))
    return Fetched(name, dest, size, got_md5, verified, False)


# --------------------------------------------------------------------------
def fetch_smellycode(data_dir: str) -> Optional[str]:
    """Download SmellyCode++.csv via the Figshare API.  Returns the CSV path."""
    print("\n-- SmellyCode++ (Figshare 28519385) --")
    req = urllib.request.Request(FIGSHARE_API.format(FIGSHARE_ARTICLE),
                                 headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            meta = json.load(r)
    except Exception as e:
        print(f"  Figshare API unreachable: {e}\n"
              f"  Download manually from "
              f"https://doi.org/10.6084/m9.figshare.{FIGSHARE_ARTICLE} "
              f"and place the CSV in {data_dir}")
        return _existing_csv(data_dir)

    files = meta.get("files", [])
    print(f"  article: {meta.get('title', '?')}")
    for f in files:
        print(f"    {f['name']:30s} {_human(f['size'])}")

    csvs = [f for f in files if f["name"].lower().endswith(".csv")]
    if not csvs:
        print("  no CSV in the article; check the record manually")
        return _existing_csv(data_dir)

    target = max(csvs, key=lambda f: f["size"])
    dest = os.path.join(data_dir, target["name"])
    got = _download(target["download_url"], dest,
                    expect_size=target.get("size", 0),
                    expect_md5=target.get("supplied_md5", "") or "")
    return got.path


def _existing_csv(data_dir: str) -> Optional[str]:
    if not os.path.isdir(data_dir):
        return None
    for n in sorted(os.listdir(data_dir)):
        if n.lower().endswith(".csv") and "smelly" in n.lower():
            p = os.path.join(data_dir, n)
            print(f"  using existing {p}")
            return p
    return None


def fetch_dacos(data_dir: str, variant: str = "extended") -> Dict[str, str]:
    """Download the DACOS dumps and files.zip from Zenodo."""
    print(f"\n-- DACOS (Zenodo {ZENODO_RECORD}, variant={variant}) --")
    wanted: List[str] = ["files.zip"]
    wanted.append("DACOSMain.sql" if variant == "main" else "DACOSExtended.sql")

    out: Dict[str, str] = {}
    for name in wanted:
        dest = os.path.join(data_dir, name)
        forms = [f.format(rec=ZENODO_RECORD, name=name) for f in ZENODO_URL_FORMS]
        got = _download(forms[0], dest, expect_md5=ZENODO_MD5.get(name, ""),
                        url_forms=forms)
        out[name] = got.path
    return out


# --------------------------------------------------------------------------
def fetch_all(cfg) -> Dict[str, str]:
    """Populate cfg with local dataset paths, downloading whatever is missing."""
    data_dir = cfg.dir_data
    os.makedirs(data_dir, exist_ok=True)
    print(f"\n===== R0: dataset acquisition =====\ndata dir: {data_dir}")

    found: Dict[str, str] = {}

    if "smellycode" in cfg.datasets:
        if cfg.smellycode_csv and os.path.exists(cfg.smellycode_csv):
            print(f"\n-- SmellyCode++ already at {cfg.smellycode_csv} --")
            found["smellycode_csv"] = cfg.smellycode_csv
        else:
            p = fetch_smellycode(data_dir)
            if p:
                cfg.smellycode_csv = p
                found["smellycode_csv"] = p
            else:
                print("  WARNING SmellyCode++ unavailable; dropping it from "
                      "cfg.datasets.  The long-file analysis (H2/R4) depends on "
                      "it - see README_PIPELINE.md.")
                cfg.datasets = [d for d in cfg.datasets if d != "smellycode"]

    if "dacos" in cfg.datasets:
        variant = getattr(cfg, "dacos_variant", "extended")
        have_sql = ((cfg.dacos_extended_sql and os.path.exists(cfg.dacos_extended_sql))
                    or (cfg.dacos_main_sql and os.path.exists(cfg.dacos_main_sql)))
        have_zip = cfg.dacos_files_zip and os.path.exists(cfg.dacos_files_zip)
        if have_sql and have_zip:
            print(f"\n-- DACOS already present --")
        else:
            got = fetch_dacos(data_dir, variant)
            cfg.dacos_files_zip = got["files.zip"]
            if variant == "main":
                cfg.dacos_main_sql = got["DACOSMain.sql"]
            else:
                cfg.dacos_extended_sql = got["DACOSExtended.sql"]
        found["dacos_files_zip"] = cfg.dacos_files_zip
        found["dacos_sql"] = cfg.dacos_extended_sql or cfg.dacos_main_sql

    if not cfg.datasets:
        raise RuntimeError("No datasets available after acquisition.")

    print("\nresolved dataset paths:")
    for k, v in found.items():
        print(f"  {k:20s} {v}")
    return found
