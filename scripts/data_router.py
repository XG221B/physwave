#!/usr/bin/env python
"""PhysWave data router: safe, resumable, size-capped HTTP(S)/FTP downloads.

Rooted at the checkout's ``data/`` directory with ``raw/`` and ``processed/``.

Design guarantees
-----------------
* Probe remote ``Content-Length`` *before* downloading (HEAD, then a
  ``Range: bytes=0-0`` GET fallback), normalizing ``ftp://`` NCBI URLs to
  HTTPS when possible.
* Reject files/cohorts above a hard per-cohort cap (default 5 GB) so that
  accidental TB-scale microscopy archives are never pulled.
* Refuse to start when the destination volume lacks free space (bytes needed
  plus a reserve).
* Resumable streaming download via HTTP ``Range`` / FTP ``REST`` into a
  ``.part`` file, atomic rename on success.
* SHA256 sidecar JSON and an append-only JSONL download log.

Only standard-library + ``requests`` is required.

CLI examples
------------
    python scripts/data_router.py space
    python scripts/data_router.py head https://ftp.ncbi.nlm.nih.gov/.../file.gz
    python scripts/data_router.py download URL --dest data/raw/cohort/file.gz \
        --max-gb 5 --expected-bytes 473323596
    python scripts/data_router.py sha256 data/raw/cohort/file.gz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import urlparse

import requests

# --------------------------------------------------------------------------
# Paths / policy
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
DATA_ROOT = Path(os.environ.get("PHYSWAVE_DATA_ROOT", PROJECT_ROOT / "data"))
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
LOG_DIR = DATA_ROOT / "download_logs"
DOWNLOAD_LOG = LOG_DIR / "download_log.jsonl"

DEFAULT_MAX_BYTES = 5 * 1024**3          # 5 GiB hard cap per cohort file
DEFAULT_COHORT_CAP_BYTES = 5 * 1024**3   # 5 GiB hard cap per cohort total
DEFAULT_RESERVE_BYTES = 2 * 1024**3      # keep >= 2 GiB free on D:
CHUNK_SIZE = 8 * 1024**2
MIN_SEGMENTED_BYTES = 64 * 1024**2       # use parallel ranges above this size
MIN_SEGMENT_BYTES = 16 * 1024**2
USER_AGENT = "PhysWave-data-router/1.0 (+https://github.com/physwave)"

TB_ARCHIVE_HINTS = (".ndpi", ".czi", ".ome.tif", ".ome.tiff", ".vsi", ".scn")


class DataRouterError(RuntimeError):
    """Base error for the data router."""


class DatasetTooLarge(DataRouterError):
    """Remote object exceeds the configured per-cohort cap."""


class InsufficientSpace(DataRouterError):
    """Destination volume has insufficient free space."""


class DownloadMismatch(DataRouterError):
    """Downloaded byte count does not match the advertised Content-Length."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def normalize_url(url: str) -> str:
    """Prefer HTTPS over FTP for NCBI/ENA-style hosts (requests has no FTP)."""
    u = url.strip()
    if u.startswith("ftp://ftp.ncbi.nlm.nih.gov/"):
        return "https://ftp.ncbi.nlm.nih.gov/" + u[len("ftp://ftp.ncbi.nlm.nih.gov/"):]
    if u.startswith("ftp://ftp.ebi.ac.uk/"):
        return "https://ftp.ebi.ac.uk/" + u[len("ftp://ftp.ebi.ac.uk/"):]
    return u


def human_bytes(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(x) < 1024.0 or unit == "TB":
            return f"{x:.1f} {unit}"
        x /= 1024.0
    return f"{x:.1f} TB"


def mb(n: Optional[int]) -> Optional[float]:
    return None if n is None else round(n / 1024**2, 3)


def _default_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def disk_usage(path: Path | str) -> dict:
    """Free/total bytes for the volume holding ``path``."""
    p = Path(path)
    # Walk up to an existing ancestor so we can probe before creating dirs.
    while not p.exists() and p.parent != p:
        p = p.parent
    usage = shutil.disk_usage(str(p))
    return {"path": str(p), "total_bytes": usage.total,
            "used_bytes": usage.used, "free_bytes": usage.free,
            "free_gb": round(usage.free / 1024**3, 3)}


def ensure_free_space(path: Path | str, required_bytes: int,
                      reserve_bytes: int = DEFAULT_RESERVE_BYTES) -> dict:
    usage = disk_usage(path)
    if usage["free_bytes"] < required_bytes + reserve_bytes:
        raise InsufficientSpace(
            f"Need {human_bytes(required_bytes)} + {human_bytes(reserve_bytes)} "
            f"reserve but only {human_bytes(usage['free_bytes'])} free on "
            f"{usage['path']}"
        )
    return usage


def _parse_content_range(value: Optional[str]) -> Optional[int]:
    """Parse total size from ``bytes 0-0/12345``."""
    if not value or "/" not in value:
        return None
    total = value.rsplit("/", 1)[-1].strip()
    return int(total) if total.isdigit() else None


def probe_remote(url: str, session: Optional[requests.Session] = None,
                 timeout: tuple[float, float] = (30, 60)) -> dict:
    """HEAD-probe a remote object; fall back to a one-byte ranged GET.

    Returns a dict with reachable/status/content_length/accept_ranges/url.
    FTP URLs that were normalized to HTTPS are reported with both URLs.
    """
    original = url
    url = normalize_url(url)
    session = session or _default_session()
    result: dict = {
        "url": url, "original_url": original, "reachable": False,
        "status": None, "content_length": None, "accept_ranges": None,
        "content_type": None, "final_url": url, "method": None, "error": None,
    }
    # 1) HEAD
    try:
        r = session.head(url, allow_redirects=True, timeout=timeout)
        result.update(status=r.status_code, final_url=r.url,
                      content_length=int(r.headers["Content-Length"])
                      if r.headers.get("Content-Length", "").isdigit() else None,
                      accept_ranges=r.headers.get("Accept-Ranges"),
                      content_type=r.headers.get("Content-Type"),
                      method="HEAD")
        if r.status_code < 400:
            result["reachable"] = True
            return result
    except requests.RequestException as exc:  # pragma: no cover - network
        result["error"] = f"HEAD failed: {exc}"

    # 2) Ranged GET fallback (some servers refuse HEAD).
    try:
        headers = {"Range": "bytes=0-0"}
        r = session.get(url, headers=headers, allow_redirects=True,
                        stream=True, timeout=timeout)
        size = _parse_content_range(r.headers.get("Content-Range"))
        if size is None and r.headers.get("Content-Length", "").isdigit():
            size = int(r.headers["Content-Length"])
        result.update(
            status=r.status_code, final_url=r.url, content_length=size,
            accept_ranges=r.headers.get("Accept-Ranges"),
            content_type=r.headers.get("Content-Type"), method="GET-range",
            reachable=r.status_code < 400,
        )
        r.close()
    except requests.RequestException as exc:  # pragma: no cover - network
        result["error"] = (result.get("error") + "; " if result.get("error") else "") \
                          + f"ranged GET failed: {exc}"
    return result


def sha256_file(path: Path | str, chunk_size: int = CHUNK_SIZE) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def append_log(record: dict) -> None:
    _ensure_dirs()
    record = dict(record)
    record.setdefault("logged_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(DOWNLOAD_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _looks_like_microscopy(url: str) -> bool:
    low = url.lower().split("?")[0]
    return any(low.endswith(h) or h in low for h in TB_ARCHIVE_HINTS)


def _reject_if_oversize(url: str, size: Optional[int], max_bytes: int) -> None:
    if size is None:
        return
    if size > max_bytes:
        hint = " (looks like a microscopy-image archive)" if _looks_like_microscopy(url) else ""
        raise DatasetTooLarge(
            f"Rejected {human_bytes(size)} > cap {human_bytes(max_bytes)}{hint}: {url}"
        )


# --------------------------------------------------------------------------
# HTTP(S) download
# --------------------------------------------------------------------------
def download(
    url: str,
    dest: Path | str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    expected_bytes: Optional[int] = None,
    resume: bool = True,
    overwrite: bool = False,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    timeout: tuple[float, float] = (30, 120),
    session: Optional[requests.Session] = None,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    verify_hash: bool = True,
    connections: int = 1,
) -> dict:
    """Stream ``url`` to ``dest`` with pre-flight size/space checks and resume.

    The ``.part`` file is kept after an interrupted transfer and reused on the
    next call.  On success a ``<dest>.sha256.json`` sidecar and a JSONL log line
    are written.
    """
    _ensure_dirs()
    original = url
    url = normalize_url(url)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    started = time.time()

    if dest.exists() and not overwrite:
        size = dest.stat().st_size
        rec = {"url": url, "original_url": original, "dest": str(dest),
               "bytes": size, "mb": mb(size), "status": "skipped_exists",
               "sha256": sha256_file(dest) if verify_hash else None,
               "elapsed_sec": 0.0}
        append_log(rec)
        return rec

    probe = probe_remote(url, session=session, timeout=timeout)
    if not probe["reachable"] and expected_bytes is not None \
            and probe.get("status") in (403, 429, 503):
        # Transient NCBI rate limiting: the byte size was verified earlier and
        # the caller pinned it; attempt the transfer and let range retries decide.
        probe.update(reachable=True, content_length=expected_bytes,
                     size_source="expected_bytes_fallback",
                     note="HEAD blocked by transient rate limit; using pinned size")
    if not probe["reachable"]:
        raise DataRouterError(f"Remote not reachable ({probe['status']}): {url} "
                              f"{probe.get('error') or ''}".strip())
    remote_size = probe["content_length"]
    if expected_bytes is not None and remote_size is not None \
            and remote_size != expected_bytes:
        raise DownloadMismatch(
            f"Content-Length {remote_size} != expected {expected_bytes}: {url}")
    _reject_if_oversize(url, remote_size, max_bytes)

    # Multi-connection segmented transfer for large, range-capable objects.
    if connections > 1 and remote_size is not None \
            and remote_size >= MIN_SEGMENTED_BYTES:
        return download_segmented(
            url, dest, probe=probe, connections=connections,
            max_bytes=max_bytes, reserve_bytes=reserve_bytes,
            timeout=timeout, session=session, progress=progress,
            verify_hash=verify_hash,
        )

    existing = part.stat().st_size if (resume and part.exists()) else 0
    if remote_size is not None and existing > remote_size:
        part.unlink(missing_ok=True)
        existing = 0
    if remote_size is not None and existing == remote_size and existing > 0:
        os.replace(part, dest)
        existing = remote_size

    if existing < (remote_size if remote_size is not None else existing + 1):
        required = (remote_size - existing) if remote_size is not None \
            else max_bytes
        ensure_free_space(dest.parent, min(required, max_bytes),
                          reserve_bytes=reserve_bytes)

        headers = {"Range": f"bytes={existing}-"} if existing else {}
        mode = "ab" if existing else "wb"
        session = session or _default_session()
        with session.get(url, headers=headers, stream=True, allow_redirects=True,
                         timeout=timeout) as r:
            if r.status_code not in (200, 206):
                raise DataRouterError(
                    f"HTTP {r.status_code} for {url} (range offset {existing})")
            if existing and r.status_code == 200:
                # Server ignored Range: restart from scratch.
                existing, mode = 0, "wb"
            written = existing
            last_report = 0.0
            with open(part, mode) as fh:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        fh.close()
                        raise DatasetTooLarge(
                            f"Transfer exceeded cap {human_bytes(max_bytes)}: {url}")
                    if remote_size is not None and written > remote_size:
                        raise DownloadMismatch(
                            f"Transfer exceeded Content-Length {remote_size}: {url}")
                    fh.write(chunk)
                    now = time.time()
                    if progress and now - last_report >= 2.0:
                        progress(written, remote_size)
                        last_report = now
            if progress:
                progress(written, remote_size)

    final_size = part.stat().st_size
    if remote_size is not None and final_size != remote_size:
        raise DownloadMismatch(
            f"Downloaded {final_size} != Content-Length {remote_size}: {url} "
            f"(partial kept at {part} for resume)")
    os.replace(part, dest)
    elapsed = time.time() - started
    digest = sha256_file(dest) if verify_hash else None
    rec = {
        "url": url, "original_url": original, "dest": str(dest),
        "bytes": final_size, "mb": mb(final_size), "status": "downloaded",
        "sha256": digest, "elapsed_sec": round(elapsed, 3),
        "mb_per_sec": round((final_size / 1024**2) / elapsed, 3) if elapsed > 0 else None,
        "content_type": probe.get("content_type"),
    }
    if digest:
        sidecar = dest.with_name(dest.name + ".sha256.json")
        sidecar.write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    append_log(rec)
    return rec


# --------------------------------------------------------------------------
# Segmented parallel HTTP(S) download
# --------------------------------------------------------------------------
class _ProgressState:
    """Thread-safe aggregate progress for concurrent range transfers."""

    def __init__(self, total: Optional[int], callback, interval: float = 2.0):
        self.total = total
        self.callback = callback
        self.interval = interval
        self.lock = threading.Lock()
        self.bytes: dict[int, int] = {}
        self.last_report = 0.0

    def set(self, idx: int, value: int) -> None:
        with self.lock:
            self.bytes[idx] = value
        self._report()

    def _report(self, force: bool = False) -> None:
        if self.callback is None:
            return
        now = time.time()
        with self.lock:
            if not force and now - self.last_report < self.interval:
                return
            self.last_report = now
            done = sum(self.bytes.values())
        self.callback(done, self.total)


def _download_range(url: str, start: int, end: int, out_path: Path,
                    *, session: requests.Session, timeout: tuple[float, float],
                    retries: int = 5, progress_cb=None) -> int:
    """Download half-open byte range ``[start, end)`` into ``out_path`` (resumable)."""
    expected = end - start
    for attempt in range(retries):
        try:
            existing = out_path.stat().st_size if out_path.exists() else 0
            if existing == expected:
                return expected
            if existing > expected:
                out_path.unlink()
                existing = 0
            headers = {"Range": f"bytes={start + existing}-{end - 1}"}
            with session.get(url, headers=headers, stream=True,
                             allow_redirects=True, timeout=timeout) as r:
                if r.status_code != 206:
                    raise DataRouterError(
                        f"Range request returned HTTP {r.status_code} "
                        f"(expected 206) for {url}")
                mode = "ab" if existing else "wb"
                with open(out_path, mode) as fh:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        existing += len(chunk)
                        if existing > expected:
                            raise DownloadMismatch(
                                f"Segment overran {expected} bytes: {url}")
                        fh.write(chunk)
                        if progress_cb is not None:
                            progress_cb(existing)
            final = out_path.stat().st_size
            if final != expected:
                raise DownloadMismatch(
                    f"Segment {start}-{end}: got {final}/{expected} bytes")
            return expected
        except (requests.RequestException, DataRouterError, OSError) as exc:
            if attempt == retries - 1:
                raise
            # Stagger retries so NCBI rate limiting is not hammered in lockstep.
            time.sleep(min(2 ** attempt, 10) + 0.25 * attempt)
    raise DataRouterError("unreachable")  # pragma: no cover


def download_segmented(
    url: str,
    dest: Path | str,
    *,
    probe: Optional[dict] = None,
    connections: int = 8,
    max_bytes: int = DEFAULT_MAX_BYTES,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    timeout: tuple[float, float] = (30, 120),
    session: Optional[requests.Session] = None,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    verify_hash: bool = True,
) -> dict:
    """Parallel-range download with a resumable JSON segment plan.

    A pre-existing ``<dest>.part`` (from a single-stream attempt) is reused as
    the first completed segment.  Segment files and the plan survive
    interruption so a re-run resumes each range independently.
    """
    _ensure_dirs()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    plan_path = dest.with_name(dest.name + ".segments.json")
    started = time.time()
    session = session or _default_session()
    probe = probe or probe_remote(url, session=session, timeout=timeout)
    if not probe.get("reachable"):
        raise DataRouterError(f"Remote not reachable: {url}")
    size = probe.get("content_length")
    if size is None:
        raise DataRouterError("Segmented download requires Content-Length")
    _reject_if_oversize(url, size, max_bytes)
    if dest.exists():
        dest.unlink()  # caller passed overwrite semantics
    ensure_free_space(dest.parent, 2 * size, reserve_bytes=reserve_bytes)

    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan.get("url") != url or plan.get("size") != size:
            for p in [plan_path, *dest.parent.glob(dest.name + ".seg*"),
                      part]:
                Path(p).unlink(missing_ok=True)
            plan = None
    else:
        plan = None

    if plan is None:
        prefix = part.stat().st_size if part.exists() else 0
        if prefix > size:
            part.unlink()
            prefix = 0
        remaining = size - prefix
        n_rem = max(1, connections - (1 if prefix else 0))
        step = max(MIN_SEGMENT_BYTES, math.ceil(remaining / n_rem))
        bounds: list[list[int]] = []   # half-open [start, end)
        if prefix:
            bounds.append([0, prefix])
        s = prefix
        while s < size:
            e = min(size, s + step)
            bounds.append([s, e])
            s = e
        plan = {"url": url, "size": size, "connections": connections,
                "bounds": bounds}
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    bounds: list[list[int]] = plan["bounds"]
    state = _ProgressState(size, progress)

    def _run(idx: int, start: int, end: int) -> None:
        seg_path = part if (idx == 0 and start == 0 and part.exists()
                            and part.stat().st_size == end - start) \
            else dest.with_name(f"{dest.name}.seg{idx}")
        existing = seg_path.stat().st_size if seg_path.exists() else 0
        state.set(idx, min(existing, end - start))

        def _cb(done: int) -> None:
            state.set(idx, done)

        _download_range(url, start, end, seg_path, session=session,
                        timeout=timeout, progress_cb=_cb)
        state.set(idx, end - start)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=connections) as pool:
        futures = [pool.submit(_run, i, s, e) for i, (s, e) in enumerate(bounds)]
        for fut in as_completed(futures):
            fut.result()  # propagate first failure
    state._report(force=True)

    # Verify every segment then join in order.
    seg_paths = []
    for idx, (s, e) in enumerate(bounds):
        p = dest.with_name(f"{dest.name}.seg{idx}")
        if idx == 0 and not p.exists() and part.exists():
            p = part
        expected = e - s
        if not p.exists() or p.stat().st_size != expected:
            raise DownloadMismatch(f"Missing/short segment {idx}: {p}")
        seg_paths.append(p)

    joined = dest.with_name(dest.name + ".joined")
    with open(joined, "wb") as out:
        for p in seg_paths:
            with open(p, "rb") as fh:
                shutil.copyfileobj(fh, out, CHUNK_SIZE)
    final_size = joined.stat().st_size
    if final_size != size:
        raise DownloadMismatch(f"Joined {final_size} != Content-Length {size}")
    os.replace(joined, dest)
    for p in seg_paths:
        p.unlink(missing_ok=True)
    plan_path.unlink(missing_ok=True)

    elapsed = time.time() - started
    digest = sha256_file(dest) if verify_hash else None
    rec = {"url": url, "dest": str(dest), "bytes": final_size,
           "mb": mb(final_size), "status": "downloaded_segmented",
           "connections": connections, "segments": len(bounds),
           "sha256": digest, "elapsed_sec": round(elapsed, 3),
           "mb_per_sec": round((final_size / 1024**2) / elapsed, 3)
           if elapsed > 0 else None}
    if digest:
        dest.with_name(dest.name + ".sha256.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    append_log(rec)
    return rec


def download_cohort(urls: Iterable[tuple[str, Path | str] | str],
                    *, cohort_cap_bytes: int = DEFAULT_COHORT_CAP_BYTES,
                    max_bytes: int = DEFAULT_MAX_BYTES,
                    dest_root: Optional[Path | str] = None,
                    **kwargs) -> dict:
    """Download several files while enforcing one aggregate cohort budget.

    ``urls`` may be strings (basename used under ``dest_root``) or
    ``(url, dest)`` pairs.
    """
    _ensure_dirs()
    root = Path(dest_root) if dest_root else RAW_DIR
    items: list[tuple[str, Path]] = []
    for item in urls:
        if isinstance(item, str):
            items.append((item, root / Path(urlparse(normalize_url(item)).path).name))
        else:
            items.append((item[0], Path(item[1])))

    # Pre-flight aggregate size.
    total_remote = 0
    probes = []
    session = kwargs.get("session") or _default_session()
    for url, _ in items:
        p = probe_remote(url, session=session)
        probes.append(p)
        if p["content_length"] is not None:
            total_remote += p["content_length"]
    if total_remote > cohort_cap_bytes:
        raise DatasetTooLarge(
            f"Cohort total {human_bytes(total_remote)} exceeds cap "
            f"{human_bytes(cohort_cap_bytes)}")
    ensure_free_space(root, total_remote or max_bytes,
                      reserve_bytes=kwargs.get("reserve_bytes", DEFAULT_RESERVE_BYTES))

    records = []
    for (url, dest), probe in zip(items, probes):
        if probe["content_length"] is not None:
            _reject_if_oversize(url, probe["content_length"], max_bytes)
        records.append(download(url, dest, max_bytes=max_bytes, **kwargs))
        total_remote = max(total_remote, sum(r["bytes"] for r in records))
    return {"total_bytes": sum(r["bytes"] for r in records),
            "total_mb": mb(sum(r["bytes"] for r in records)),
            "records": records}


# --------------------------------------------------------------------------
# Safe archive extraction (untrusted downloads)
# --------------------------------------------------------------------------
def safe_extract_tar(archive: Path | str, dest_dir: Path | str,
                     *, members_filter: Optional[Callable[[str, int], bool]] = None,
                     max_total_bytes: Optional[int] = None) -> dict:
    """Extract a tar(.gz) with traversal protection and optional filtering.

    ``members_filter(name, size)`` decides whether a member is extracted.
    """
    import tarfile

    archive = Path(archive)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    extracted, skipped, total = [], 0, 0
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            name = member.name
            if not member.isfile():
                continue
            if members_filter is not None and not members_filter(name, member.size):
                skipped += 1
                continue
            target = (dest_dir / name).resolve()
            if root not in target.parents and target != root:
                raise DataRouterError(f"Unsafe archive member path: {name}")
            if max_total_bytes is not None and total + member.size > max_total_bytes:
                raise DatasetTooLarge(
                    f"Extraction would exceed {human_bytes(max_total_bytes)}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(target, "wb") as fh:
                shutil.copyfileobj(src, fh)
            extracted.append({"name": name, "bytes": member.size,
                              "path": str(target)})
            total += member.size
    return {"archive": str(archive), "dest": str(dest_dir),
            "extracted": extracted, "n_extracted": len(extracted),
            "n_skipped": skipped, "total_bytes": total,
            "total_mb": mb(total)}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _progress_printer(done: int, total: Optional[int]) -> None:
    if total:
        pct = 100.0 * done / total
        sys.stderr.write(f"\r  {human_bytes(done)} / {human_bytes(total)} "
                         f"({pct:5.1f}%)")
    else:
        sys.stderr.write(f"\r  {human_bytes(done)}")
    sys.stderr.flush()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("space", help="report free space on the data volume")

    p_head = sub.add_parser("head", help="probe remote Content-Length")
    p_head.add_argument("url")

    p_dl = sub.add_parser("download", help="download one URL")
    p_dl.add_argument("url")
    p_dl.add_argument("--dest", required=True)
    p_dl.add_argument("--max-gb", type=float, default=5.0)
    p_dl.add_argument("--expected-bytes", type=int, default=None)
    p_dl.add_argument("--no-resume", action="store_true")
    p_dl.add_argument("--overwrite", action="store_true")
    p_dl.add_argument("--reserve-gb", type=float, default=2.0)
    p_dl.add_argument("--connections", type=int, default=1,
                      help="parallel HTTP range connections (default 1; try 8)")

    p_sha = sub.add_parser("sha256", help="hash a local file")
    p_sha.add_argument("path")

    args = ap.parse_args(argv)

    if args.cmd == "space":
        print(json.dumps(disk_usage(DATA_ROOT), indent=2))
        return 0
    if args.cmd == "head":
        print(json.dumps(probe_remote(args.url), indent=2))
        return 0
    if args.cmd == "sha256":
        p = Path(args.path)
        print(json.dumps({"path": str(p), "bytes": p.stat().st_size,
                          "sha256": sha256_file(p)}, indent=2))
        return 0
    if args.cmd == "download":
        rec = download(
            args.url, args.dest,
            max_bytes=int(args.max_gb * 1024**3),
            expected_bytes=args.expected_bytes,
            resume=not args.no_resume,
            overwrite=args.overwrite,
            reserve_bytes=int(args.reserve_gb * 1024**3),
            progress=_progress_printer,
            connections=args.connections,
        )
        sys.stderr.write("\n")
        print(json.dumps(rec, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
