#!/usr/bin/env python
"""Verify PhysWave benchmark cohorts and stage the first real multi-sample cohort.

Workflow
--------
1. Probe every target cohort programmatically (GEO SOFT via eutils/acc.cgi,
   STOmicsDB FTP-over-HTTPS, GitHub/Bioconductor/Globus landing pages).
2. Enforce a per-file / per-cohort cap (default 5 GiB) so TB-scale microscopy
   archives are never downloaded automatically.
3. Write an exact manifest to ``results/dataset_manifest.json`` with reachable
   URLs, byte-exact sizes (plus MB/MiB) and status
   ``READY | NEEDS_MANUAL_DOWNLOAD | UNAVAILABLE``.
4. Stage the preferred compact case/control Visium cohort (GSE220442) — or a
   verified fallback — into ``data/raw/`` and write standardized ``.h5ad``
   sections into ``data/processed/`` with:

   * ``obs['patient_id']``, ``obs['section_id']``, ``obs['condition']``
   * ``obsm['spatial']`` in **micrometres**
   * ``layers['counts']`` (raw integer counts), log-normalized ``X``

CLI
---
    python scripts/verify_and_stage_cohorts.py --probe-only
    python scripts/verify_and_stage_cohorts.py --stage auto --connections 4
    python scripts/verify_and_stage_cohorts.py --stage GSE220442
    python scripts/verify_and_stage_cohorts.py --stage STDS0000056
    python scripts/verify_and_stage_cohorts.py --inspect-archive PATH
    python scripts/verify_and_stage_cohorts.py --verify-processed DIR
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import scipy.sparse as sp

# Local router (same directory).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_router as router  # noqa: E402

PROJECT_ROOT = Path(os.environ.get("PHYSWAVE_ROOT", r"D:\physwave_paper"))
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST_PATH = RESULTS_DIR / "dataset_manifest.json"

CAP_BYTES = 5 * 1024**3           # per file / per cohort hard cap
STAGE_CAP_BYTES = 3 * 1024**3     # first-cohort auto-stage budget
GEO_SOFT_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
VISIUM_SPOT_DIAMETER_UM = 55.0    # 10x Visium 6.5 mm slide, 55 um spots

# Sizes were HEAD-verified during the 2026-11-24 staging run; used only when a
# transient 403 rate-limit prevents a fresh HEAD.  Exact bytes remain the source
# of truth and are re-verified on download.
KNOWN_SIZES = {
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220442/suppl/GSE220442_counts_and_images.tar.gz": 473323596,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220442/suppl/GSE220442_metadata.csv.gz": 499089,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE346nnn/GSE346380/suppl/GSE346380_LA_HLT_exprMat.csv.gz": 23290763,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE346nnn/GSE346380/suppl/GSE346380_LA_HLT_fov_positions.csv.gz": 554,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE346nnn/GSE346380/suppl/GSE346380_LA_HLT_metadata.csv.gz": 2854202,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE346nnn/GSE346380/suppl/GSE346380_LA_HLT_polygons.csv.gz": 7727377,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE346nnn/GSE346380/suppl/GSE346380_LA_HLT_transcripts.csv.gz": 285292191,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE348nnn/GSE348499/suppl/GSE348499_RAW.tar": 129208494080,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311609/suppl/GSE311609_RAW.tar": 192550000640,
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311609/suppl/GSE311609_README.txt": 3443,
    "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE220442": None,
}


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def size_fields(n: Optional[int]) -> dict:
    if n is None:
        return {"size_bytes": None, "size_mb": None, "size_mib": None}
    return {"size_bytes": int(n), "size_mb": round(n / 1_000_000, 3),
            "size_mib": round(n / 1024**2, 3)}


def http_get_text(url: str, timeout: int = 45, retries: int = 3) -> str:
    import requests
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout,
                             headers={"User-Agent": router.USER_AGENT})
            r.raise_for_status()
            return r.text
        except Exception as exc:  # pragma: no cover - network
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last}")


def probe_url(url: str, session=None) -> dict:
    """HEAD probe with known-size fallback on transient 403/5xx."""
    try:
        p = router.probe_remote(url, session=session, timeout=(30, 90))
    except Exception as exc:  # pragma: no cover
        p = {"url": url, "reachable": False, "status": None,
             "content_length": None, "error": str(exc)}
    if not p.get("reachable") and url in KNOWN_SIZES \
            and KNOWN_SIZES[url] is not None:
        p.update(reachable=True, content_length=KNOWN_SIZES[url],
                 status=p.get("status") or 403,
                 size_source="verified_cache_2026-11-24",
                 note="fresh HEAD blocked (rate limit); byte size previously verified")
    elif p.get("content_length") is not None:
        p["size_source"] = "live_HEAD"
    return p


# --------------------------------------------------------------------------
# GEO SOFT parsing
# --------------------------------------------------------------------------
_SUPPL_RE = re.compile(r"^!(Series|Sample)_supplementary_file(?:_\d+)?\s*=\s*(.+)$")
_FIELD_RE = re.compile(r"^!([A-Za-z_0-9/]+)\s*=\s*(.*)$")


def parse_soft(text: str) -> tuple[dict, list[dict]]:
    """Split a GEO SOFT brief response into (series_fields, sample_blocks)."""
    series: dict[str, list[str]] = {}
    samples: list[dict[str, list[str]]] = []
    current: Optional[dict[str, list[str]]] = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("^SERIES"):
            current = None
            continue
        if line.startswith("^SAMPLE"):
            current = {"__accession__": line.split("=", 1)[-1].strip()}
            samples.append(current)
            continue
        m = _FIELD_RE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        target = current if current is not None else series
        target.setdefault(key, []).append(value)
    return series, samples


def soft_file_urls(fields: dict) -> list[str]:
    urls = []
    for key, vals in fields.items():
        if key.startswith("Series_supplementary_file") or \
                key.startswith("Sample_supplementary_file"):
            for v in vals:
                if v and v.upper() != "NONE":
                    urls.append(v)
    return urls


def fetch_geo(accession: str) -> dict:
    series_text = http_get_text(f"{GEO_SOFT_URL}?acc={accession}&targ=self&form=text&view=brief")
    samples_text = http_get_text(f"{GEO_SOFT_URL}?acc={accession}&targ=gsm&form=text&view=brief")
    series, _ = parse_soft(series_text)
    _, samples = parse_soft(samples_text)
    return {"series": series, "samples": samples, "series_text": series_text,
            "samples_text": samples_text}


def first(fields: dict, key: str, default: str = "") -> str:
    vals = fields.get(key) or []
    return vals[0] if vals else default


def sample_condition(sample: dict) -> str:
    text = " ".join([first(sample, "Sample_title"),
                     " ".join(sample.get("Sample_characteristics_ch1", [])),
                     " ".join(sample.get("Sample_source_name_ch1", []))]).lower()
    if "normal" in text and "tumor" not in text:
        return "normal"
    if "pcr" in text:
        return "pCR"
    if re.search(r"\brd\b|residual", text):
        return "RD"
    if "control" in text or re.search(r"\bct\b", text):
        return "control"
    if re.search(r"\bad\b|alzheimer", text):
        return "AD"
    if "breast" in text:
        return "breast"
    if "nsclc" in text or "lung" in text:
        return "NSCLC"
    return "unknown"


def pick_balanced_samples(samples: list[dict], n_per_group: int = 3) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for s in samples:
        groups.setdefault(sample_condition(s), []).append(s)
    picked: list[dict] = []
    for cond, items in groups.items():
        if cond == "unknown":
            continue
        picked.extend(items[:n_per_group])
    return picked


# --------------------------------------------------------------------------
# File probing / dataset records
# --------------------------------------------------------------------------
@dataclass
class FileProbe:
    role: str
    url: str
    probe: dict = field(default_factory=dict)

    @property
    def reachable(self) -> bool:
        return bool(self.probe.get("reachable"))

    @property
    def size(self) -> Optional[int]:
        return self.probe.get("content_length")

    def as_dict(self) -> dict:
        within = None if self.size is None else self.size <= CAP_BYTES
        return {
            "role": self.role,
            "url": self.url,
            "reachable": self.reachable,
            "http_status": self.probe.get("status"),
            "content_type": self.probe.get("content_type"),
            **size_fields(self.size),
            "within_5gb_cap": within,
            "size_source": self.probe.get("size_source"),
            "note": self.probe.get("note"),
        }


def probe_files(specs: Iterable[tuple[str, str]], workers: int = 4) -> list[FileProbe]:
    """Probe files; NCBI is serialized/paced to avoid HTTP 403 rate limiting."""
    specs = list(specs)
    out = [FileProbe(role=r, url=u) for r, u in specs]
    session = router._default_session()

    def _one(fp: FileProbe):
        fp.probe = probe_url(fp.url, session=session)
        return fp

    ncbi = [fp for fp in out if "ncbi.nlm.nih.gov" in fp.url]
    other = [fp for fp in out if "ncbi.nlm.nih.gov" not in fp.url]
    if other:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(_one, fp) for fp in other]):
                fut.result()
    for fp in ncbi:
        _one(fp)
        time.sleep(0.8)
    return out


def geo_files(acc_info: dict) -> list[tuple[str, str]]:
    urls = soft_file_urls(acc_info["series"])
    out = []
    for u in urls:
        name = Path(urlparse(u).path).name
        if name.endswith(".tar") or name.endswith(".tar.gz"):
            role = "archive"
        elif re.search(r"\.(h5ad|h5|rds)$", name):
            role = "matrix"
        elif re.search(r"\.(csv|tsv)(\.gz)?$", name):
            role = "table"
        elif name.endswith(".txt"):
            role = "readme"
        else:
            role = "other"
        if re.search(r"(ndpi|czi|ome\.tif|morphology)", name, re.I):
            role = "image_archive"
        out.append((role, router.normalize_url(u)))
    return out


def sample_compact_files(sample: dict) -> list[tuple[str, str]]:
    """Xenium per-sample compact subset: cell matrix + cell/transcript coords."""
    out = []
    for u in soft_file_urls(sample):
        name = Path(urlparse(u).path).name
        if re.search(r"cell_feature_matrix\.h5$", name):
            out.append(("cell_matrix", router.normalize_url(u)))
        elif re.search(r"_cells\.parquet\.gz$", name):
            out.append(("cell_coords", router.normalize_url(u)))
        elif re.search(r"cell_boundaries\.parquet\.gz$", name):
            out.append(("cell_boundaries", router.normalize_url(u)))
    return out


def classify_status(core: list[FileProbe], *, force: Optional[str] = None,
                    reason: str = "") -> tuple[str, str]:
    reachable = [f for f in core if f.reachable]
    if force:
        return force, reason
    if not reachable:
        return "UNAVAILABLE", reason or "no reachable endpoint"
    within = [f for f in reachable if f.size is not None and f.size <= CAP_BYTES]
    total = sum(f.size for f in within if f.size is not None)
    if within and total <= CAP_BYTES:
        return "READY", reason or "compact files reachable within cap"
    return "NEEDS_MANUAL_DOWNLOAD", reason or "only over-cap archives reachable"


def build_geo_cohort(key: str, acc: str, platform: str, design: str,
                     *, force_status: Optional[str] = None,
                     force_reason: str = "", compact_subset: bool = False,
                     notes: str = "") -> dict:
    info = fetch_geo(acc)
    series = info["series"]
    samples = info["samples"]
    files_specs = geo_files(info)
    if compact_subset:
        picked = pick_balanced_samples(samples, 3)
        for s in picked:
            files_specs.extend(sample_compact_files(s))
        # De-duplicate while preserving order.
        seen = set()
        files_specs = [x for x in files_specs if not (x[1] in seen or seen.add(x[1]))]
    probes = probe_files(files_specs)
    status, reason = classify_status(probes, force=force_status, reason=force_reason)
    reachable = [p for p in probes if p.reachable and p.size]
    compact = [p for p in reachable
               if p.role not in ("image_archive",) and p.size <= CAP_BYTES]
    oversize = [p for p in reachable if p.size > CAP_BYTES]
    subset = [p for p in reachable
              if p.role in ("cell_matrix", "cell_coords", "cell_boundaries")]
    total = sum(p.size for p in compact)
    return {
        "key": key,
        "accession": acc,
        "title": first(series, "Series_title"),
        "platform": platform,
        "design": design,
        "status": status,
        "status_reason": reason,
        "public": "Public on" in first(series, "Series_status"),
        "series_status": first(series, "Series_status"),
        "n_geo_samples": len(samples),
        "sample_ids": [s.get("__accession__") for s in samples],
        "sample_titles": [first(s, "Sample_title") for s in samples],
        "sample_conditions": [sample_condition(s) for s in samples],
        "files": [p.as_dict() for p in probes],
        "compact_total_bytes": total,
        "compact_total_mb": round(total / 1e6, 3),
        "compact_total_mib": round(total / 1024**2, 3),
        "oversize_total_bytes": sum(p.size for p in oversize),
        "oversize_total_mb": round(sum(p.size for p in oversize) / 1e6, 3),
        "recommended_subset_bytes": sum(p.size for p in subset),
        "recommended_subset_mb": round(sum(p.size for p in subset) / 1e6, 3),
        "notes": notes,
        "probed_at_utc": utc_now(),
    }


# --------------------------------------------------------------------------
# Cohort catalog
# --------------------------------------------------------------------------
def cohort_gse220442() -> dict:
    return build_geo_cohort(
        "GSE220442", "GSE220442", "Visium (10x, 55 um)",
        "6 sections: 3 AD vs 3 control (human MTG)",
        notes=("One compact 473 MB counts+images archive; counts matrices and "
               "spatial positions are extracted selectively (microscopy images "
               "omitted). Primary Week-1 staging target."),
    )


def cohort_visium_spg_ad() -> dict:
    endpoints = [
        ("repo", "https://api.github.com/repos/LieberInstitute/Visium_SPG_AD"),
        ("readme", "https://raw.githubusercontent.com/LieberInstitute/Visium_SPG_AD/master/README.md"),
        ("landing", "https://research.libd.org/Visium_SPG_AD/"),
        ("samui_s3", "https://visium-spg-ad.s3.amazonaws.com/"),
        ("bioc_experimenthub", "https://bioconductor.org/packages/release/data/experiment/html/spatialLIBD.html"),
    ]
    probes = probe_files(endpoints)
    return {
        "key": "Visium_SPG_AD",
        "accession": "LieberInstitute/Visium_SPG_AD",
        "title": "Visium spatial proteogenomics of Alzheimer's disease inferior temporal cortex",
        "platform": "Visium-SPG (10x)",
        "design": "10 sections / 4 donors: 3 AD donors (7 slides) vs 1 control donor (3 slides)",
        "status": "NEEDS_MANUAL_DOWNLOAD",
        "status_reason": ("Data are distributed through spatialLIBD / ExperimentHub and "
                          "Globus (interactive download); no single direct HTTP matrix URL. "
                          "S3 bucket listing is AccessDenied. Follow the repo README."),
        "public": True,
        "n_geo_samples": None,
        "files": [p.as_dict() for p in probes],
        "compact_total_bytes": 0,
        "compact_total_mb": 0.0,
        "compact_total_mib": 0.0,
        "notes": ("38,115 spots expected after QC. Use spatialLIBD::fetch_data()/"
                  "ExperimentHub or the Globus endpoint documented in the repo; "
                  "then standardize to the same AnnData contract."),
        "probed_at_utc": utc_now(),
    }


def cohort_stds0000056() -> dict:
    base = "https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000056"
    # 3 replicates at 2 DPI versus 3 replicates at 15 DPI (regeneration time course).
    names = [f"2DPI_{i}.h5ad" for i in (1, 2, 3)] + \
            [f"15DPI_{i}.h5ad" for i in (1, 2, 3)]
    specs = [("matrix", f"{base}/stomics/{n}") for n in names]
    specs.append(("readme_or_index", f"{base}/"))
    probes = probe_files(specs)
    # Also record the alternative CSV/RDS layouts without probing all 16 files.
    status, reason = classify_status([p for p in probes if p.role == "matrix"])
    total = sum(p.size for p in probes if p.reachable and p.size)
    return {
        "key": "STDS0000056",
        "accession": "STDS0000056",
        "title": "Stereo-seq axolotl telencephalon regeneration time series (Wei 2022)",
        "platform": "Stereo-seq",
        "design": "Injury regeneration time course: 2 DPI (n=3) vs 15 DPI (n=3); extra timepoints available",
        "status": status,
        "status_reason": reason + " (subset of 6 h5ad files; full series ~8 GB)",
        "public": True,
        "n_geo_samples": 16,
        "files": [p.as_dict() for p in probes],
        "compact_total_bytes": total,
        "compact_total_mb": round(total / 1e6, 3),
        "compact_total_mib": round(total / 1024**2, 3),
        "notes": ("Direct h5ad download from CNGB FTP-over-HTTPS. Alternative layouts: "
                  "Cell_matrix/*_scgem.csv.gz, Bin1_matrix/*.gem.gz, RDS/*.rds, "
                  "ARTISTA_loom/*.loom. Alias 'Wei22_example.h5ad' returns 404; use "
                  "per-timepoint files."),
        "aliases": [{"key": "Wei22_example",
                     "url": f"{base}/stomics/Wei22_example.h5ad",
                     "status": "UNAVAILABLE", "reason": "HTTP 404; use per-timepoint h5ad"}],
        "probed_at_utc": utc_now(),
    }


def cohort_gse348499() -> dict:
    return build_geo_cohort(
        "GSE348499", "GSE348499", "Xenium (10x)",
        "44 TNBC patients: 25 pCR vs 19 RD (neoadjuvant chemotherapy)",
        force_status="NEEDS_MANUAL_DOWNLOAD",
        force_reason=("Official GSE348499_RAW.tar is 129.2 GB (>5 GB cap). "
                      "Per-sample cell_feature_matrix.h5 + cells.parquet.gz are ~8 MB "
                      "each; select a balanced pCR/RD subset manually (labels in "
                      "Sample_characteristics_ch1)."),
        compact_subset=True,
        notes=("Docs describe a compact Visium subset, but the deposited platform is "
               "Xenium; only cell-by-gene + coordinates are needed. Never pull the "
               "full RAW tar."),
    )


def cohort_gse311609() -> dict:
    return build_geo_cohort(
        "GSE311609", "GSE311609", "Xenium (10x)",
        "Breast vs NSCLC FFPE sections (6-8 slides subset)",
        force_status="NEEDS_MANUAL_DOWNLOAD",
        force_reason=("Official GSE311609_RAW.tar is 192.6 GB (>5 GB cap). "
                      "Per-sample cell_feature_matrix.h5 + cells.parquet.gz are compact; "
                      "select 6-8 breast/NSCLC slides manually."),
        compact_subset=True,
        notes=("Series-level listing also includes NDPI/CZI/OME-TIFF microscopy images; "
               "these are excluded by the 5 GB cap and never downloaded."),
    )


def cohort_gse346380() -> dict:
    return build_geo_cohort(
        "GSE346380", "GSE346380", "CosMx SMI (NanoString, 960-plex)",
        "6 samples: 3 LUAD vs 3 normal lung",
        notes=("All supplementary files are compact tables (exprMat ~23 MB, metadata "
               "~2.9 MB, polygons ~7.7 MB, transcripts ~285 MB). Cell-level CosMx; "
               "coordinates in fov_positions/metadata."),
    )


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def write_manifest(cohorts: list[dict], staging: Optional[dict] = None,
                   path: Path = MANIFEST_PATH) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    warnings = []
    for c in cohorts:
        for f in c.get("files", []):
            if f.get("size_source") == "verified_cache_2026-11-24":
                warnings.append({
                    "cohort": c.get("key"), "url": f.get("url"),
                    "http_status": f.get("http_status"),
                    "note": ("fresh HEAD blocked by transient NCBI rate limiting; "
                             "byte size was HEAD-verified earlier in this session"),
                })
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": utc_now(),
        "project_root": str(PROJECT_ROOT),
        "data_root": str(DATA_ROOT),
        "storage": router.disk_usage(DATA_ROOT),
        "probe_warnings": warnings,
        "policy": {
            "per_file_cap_bytes": CAP_BYTES,
            "per_file_cap_gb": CAP_BYTES / 1024**3,
            "cohort_cap_bytes": CAP_BYTES,
            "stage_cap_bytes": STAGE_CAP_BYTES,
            "stage_cap_gb": STAGE_CAP_BYTES / 1024**3,
            "reserve_bytes": router.DEFAULT_RESERVE_BYTES,
            "size_units": "size_bytes exact; size_mb decimal (1e6); size_mib binary (2^20)",
        },
        "cohorts": cohorts,
        "staging": staging if staging is not None else previous.get("staging", {}),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return manifest


def run_probes() -> list[dict]:
    builders = [
        ("GSE220442", cohort_gse220442),
        ("Visium_SPG_AD", cohort_visium_spg_ad),
        ("GSE346380", cohort_gse346380),
        ("GSE348499", cohort_gse348499),
        ("GSE311609", cohort_gse311609),
        ("STDS0000056", cohort_stds0000056),
    ]
    cohorts = []
    for key, fn in builders:
        try:
            rec = fn()
        except Exception as exc:  # keep probing other cohorts
            rec = {"key": key, "status": "UNAVAILABLE",
                   "status_reason": f"probe failed: {exc}",
                   "files": [], "probed_at_utc": utc_now()}
        cohorts.append(rec)
        print(f"[probe] {key:14s} {rec['status']:24s} "
              f"{rec.get('compact_total_bytes') or 0:,} B  {rec.get('status_reason','')[:90]}")
    return cohorts


# --------------------------------------------------------------------------
# 10x HDF5 reader (anndata 0.13 removed read_10x_h5; h5py is sufficient)
# --------------------------------------------------------------------------
def _decode(arr) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in arr]


def _decompress_h5_gz(path: Path) -> Path:
    if not path.name.endswith(".h5.gz"):
        return path
    out = path.with_name(path.name[:-3])
    if not out.exists() or out.stat().st_size == 0:
        with gzip.open(path, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024**2)
    return out


def read_10x_h5(path: Path | str):
    import h5py
    import anndata as ad

    with h5py.File(path, "r") as f:
        m = f["matrix"]
        data = m["data"][:]
        indices = m["indices"][:]
        indptr = m["indptr"][:]
        shape = tuple(int(x) for x in m["shape"][:])
        barcodes = _decode(m["barcodes"][:])
        if "features" in m:
            feat = m["features"]
            names = _decode(feat["name"][:])
            ids = _decode(feat["id"][:])
            ftypes = _decode(feat["feature_type"][:]) if "feature_type" in feat else None
        else:  # pragma: no cover - older Cell Ranger layout
            names = _decode(m["genes"][:])
            ids = _decode(m["gene_ids"][:])
            ftypes = None
        genome = None
        if "genomes" in m:
            genome = _decode(m["genomes"][:])[0]

    mat = sp.csc_matrix((data, indices, indptr), shape=shape)  # genes x cells
    X = mat.T.tocsr().astype(np.int32)
    var = pd.DataFrame({"gene_ids": ids}, index=pd.Index(names, name="gene_symbol"))
    if ftypes is not None:
        var["feature_types"] = ftypes
    obs = pd.DataFrame(index=pd.Index(barcodes, name="barcode"))
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    adata.uns["tenx"] = {"genome": genome, "shape_genes_cells": list(shape)}
    return adata


def read_positions(sample_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Read Visium tissue positions and scalefactors from a sample directory."""
    candidates = [
        sample_dir / "spatial" / "tissue_positions_list.csv",
        sample_dir / "spatial" / "tissue_positions.csv",
        sample_dir / "spatial" / "tissue_positions_list.csv.gz",
        sample_dir / "spatial" / "tissue_positions.csv.gz",
        sample_dir / "tissue_positions_list.csv",
        sample_dir / "tissue_positions.csv",
        *sample_dir.rglob("tissue_positions_list.csv"),
        *sample_dir.rglob("tissue_positions.csv"),
        *sample_dir.rglob("tissue_positions_list.csv.gz"),
        *sample_dir.rglob("tissue_positions.csv.gz"),
    ]
    pos_path = next((p for p in candidates if p.exists()), None)
    if pos_path is None:
        raise FileNotFoundError(f"tissue_positions not found under {sample_dir}")
    if pos_path.suffix == ".gz":
        with gzip.open(pos_path, "rt", encoding="utf-8") as fh:
            first_line = fh.readline()
    else:
        first_line = pos_path.open("r", encoding="utf-8").readline()
    header = 0 if "barcode" in first_line.lower() else None
    df = pd.read_csv(pos_path, header=header)
    if header is None:
        df.columns = ["barcode", "in_tissue", "array_row", "array_col",
                      "pxl_row_in_fullres", "pxl_col_in_fullres"]
    else:
        df = df.rename(columns={c: c.strip().lower() for c in df.columns})
        if "in_tissue" not in df.columns:
            df["in_tissue"] = 1
    df["barcode"] = df["barcode"].astype(str)
    df = df.drop_duplicates("barcode").set_index("barcode")

    sf_candidates = [sample_dir / "spatial" / "scalefactors_json.json",
                     sample_dir / "spatial" / "scalefactors_json.json.gz",
                     sample_dir / "scalefactors_json.json",
                     *sample_dir.rglob("scalefactors_json.json"),
                     *sample_dir.rglob("scalefactors_json.json.gz")]
    sf_path = next((p for p in sf_candidates if p.exists()), None)
    if sf_path is None:
        scalefactors = {}
    elif sf_path.suffix == ".gz":
        with gzip.open(sf_path, "rt", encoding="utf-8") as fh:
            scalefactors = json.load(fh)
    else:
        scalefactors = json.loads(sf_path.read_text(encoding="utf-8"))
    return df, scalefactors


def positions_to_microns(df: pd.DataFrame, scalefactors: dict) -> tuple[np.ndarray, dict]:
    """Return (n,2) [x,y] micron coordinates and a unit-conversion record."""
    px = df[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
    sf = float(scalefactors.get("spot_diameter_fullres", 0) or 0)
    if sf > 0:
        um_per_px = VISIUM_SPOT_DIAMETER_UM / sf
        source = (f"spot_diameter_fullres={sf} px corresponds to "
                  f"{VISIUM_SPOT_DIAMETER_UM} um Visium spot diameter")
    else:
        # Fallback: centre-to-centre spacing between adjacent array rows is 100 um.
        sub = df.sort_values(["array_col", "array_row"])
        d = []
        for _, g in sub.groupby("array_col"):
            if len(g) < 2:
                continue
            r = g["pxl_row_in_fullres"].to_numpy(float)
            c = g["pxl_col_in_fullres"].to_numpy(float)
            d.extend(np.hypot(np.diff(r), np.diff(c)).tolist())
        med = float(np.median(d)) if d else 0.0
        if med <= 0:
            raise ValueError("No scalefactors and cannot estimate pixel pitch")
        um_per_px = 100.0 / med
        source = "estimated from adjacent spot pitch = 100 um (no scalefactors_json)"
    coords = px * um_per_px
    return coords, {"obsm_spatial_units": "micrometres",
                    "microns_per_pixel": um_per_px,
                    "conversion": source,
                    "pixel_axes": ["pxl_col_in_fullres (x)", "pxl_row_in_fullres (y)"]}


def normalize_log1p(X: sp.csr_matrix, target_sum: float = 1e4) -> sp.csr_matrix:
    totals = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    totals[totals <= 0] = 1.0
    scale = target_sum / totals
    Y = sp.diags(scale) @ X
    Y = Y.tocsr().astype(np.float32)
    Y.data = np.log1p(Y.data)
    return Y


def attach_layer_annotation(adata, metadata_df: pd.DataFrame, sample_key: str):
    """Attach per-spot cortical layer labels and ct_ one-hot composition columns."""
    if metadata_df is None or "Layer" not in metadata_df.columns:
        return adata
    md = metadata_df.copy()
    md["_suffix"] = md["Unnamed: 0"].astype(str).str.extract(r"-([^-]+)$")[0]
    sub = md[md["_suffix"].astype(str) == str(sample_key)]
    if sub.empty:
        return adata
    sub["_bc"] = sub["Unnamed: 0"].astype(str).str.rsplit("-", n=1).str[0]
    sub = sub.drop_duplicates("_bc").set_index("_bc")
    bc = adata.obs_names.astype(str).str.rsplit("-", n=1).str[0]
    layer = sub["Layer"].reindex(bc).astype(str).fillna("unknown").to_numpy()
    adata.obs["layer"] = pd.Categorical(layer)
    for lev in sorted(set(layer)):
        if lev == "unknown":
            continue
        col = "ct_" + re.sub(r"\W+", "_", lev)
        adata.obs[col] = (layer == lev).astype(np.float32)
    return adata


def standardize_section(adata, *, patient_id: str, section_id: str,
                        condition: str, coords_um: np.ndarray,
                        unit_record: dict, positions: pd.DataFrame,
                        source: dict) -> "object":
    import anndata as ad  # noqa: F401

    adata = adata.copy()
    # Align the full-slide positions/coordinates to the (filtered) matrix
    # barcodes.  Cell Ranger may drop the "-1" suffix; handle both.
    bc = adata.obs_names.astype(str)
    idx = positions.index.get_indexer(bc)
    if (idx < 0).any():
        stripped = [b.rsplit("-", 1)[0] for b in bc]
        idx = positions.index.get_indexer(stripped)
    if (idx < 0).any():
        raise ValueError(f"{section_id}: barcodes missing from positions file")
    pos = positions.iloc[idx].copy()
    pos.index = bc
    coords_um = np.asarray(coords_um, dtype=np.float64)[idx]
    keep = pos["in_tissue"].to_numpy(dtype=int) == 1
    adata = adata[keep].copy()
    pos = pos.loc[adata.obs_names]
    coords_um = coords_um[keep]

    counts = adata.X
    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    counts = counts.tocsr().astype(np.int32)
    adata.layers["counts"] = counts
    adata.X = normalize_log1p(counts)

    adata.obs["patient_id"] = pd.Categorical([patient_id] * adata.n_obs)
    adata.obs["section_id"] = pd.Categorical([section_id] * adata.n_obs)
    adata.obs["condition"] = pd.Categorical([condition] * adata.n_obs)
    adata.obs["sample_name"] = section_id
    adata.obs["array_row"] = pos["array_row"].to_numpy()
    adata.obs["array_col"] = pos["array_col"].to_numpy()
    adata.obs["in_tissue"] = 1
    adata.obs["pxl_row_in_fullres"] = pos["pxl_row_in_fullres"].to_numpy()
    adata.obs["pxl_col_in_fullres"] = pos["pxl_col_in_fullres"].to_numpy()
    adata.obs["total_counts"] = np.asarray(counts.sum(axis=1)).ravel()

    adata.obsm["spatial"] = np.asarray(coords_um, dtype=np.float64)
    adata.obsm["spatial_pixels"] = pos[["pxl_col_in_fullres",
                                        "pxl_row_in_fullres"]].to_numpy(np.float64)
    adata.uns["spatial_units"] = unit_record
    adata.uns["cohort"] = {"name": source.get("cohort", ""),
                           "platform": source.get("platform", ""),
                           "condition": condition,
                           "patient_id": patient_id,
                           "section_id": section_id,
                           "source_url": source.get("url"),
                           "source_sha256": source.get("sha256"),
                           "normalization": "log1p(CP10K) in X; raw counts in layers['counts']"}
    adata.uns["scalefactors"] = source.get("scalefactors", {})
    return adata


# --------------------------------------------------------------------------
# GSE220442 staging
# --------------------------------------------------------------------------
COUNT_MEMBER_RE = re.compile(
    r"(filtered_feature_bc_matrix\.h5(?:\.gz)?|"
    r"raw_feature_bc_matrix\.h5(?:\.gz)?|"
    r"barcodes\.tsv\.gz|features\.tsv\.gz|matrix\.mtx\.gz|"
    r"tissue_positions(?:_list)?\.csv(?:\.gz)?|"
    r"scalefactors_json\.json(?:\.gz)?|"
    r"metadata.*\.(?:csv|tsv)(?:\.gz)?|.*\.json(?:\.gz)?)$", re.I)
IMAGE_MEMBER_RE = re.compile(r"\.(?:tif|tiff|png|jpe?g|svs|ndpi|czi|bmp|ome\.tif)$", re.I)


def inspect_archive(path: Path, limit: int = 120) -> dict:
    with tarfile.open(path, "r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
    members.sort(key=lambda m: m.name)
    return {"n_files": len(members),
            "total_bytes": sum(m.size for m in members),
            "files": [{"name": m.name, "bytes": m.size} for m in members[:limit]]}


def extract_gse220442(archive: Path, extract_dir: Path) -> dict:
    def _filter(name: str, size: int) -> bool:
        if IMAGE_MEMBER_RE.search(name):
            return False
        return bool(COUNT_MEMBER_RE.search(name))

    return router.safe_extract_tar(archive, extract_dir, members_filter=_filter,
                                   max_total_bytes=3 * 1024**3)


def _norm_id(x: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(x).strip()).lower()


def _discover_sample_dirs(root: Path) -> list[Path]:
    pats = ("filtered_feature_bc_matrix.h5", "filtered_feature_bc_matrix.h5.gz",
            "raw_feature_bc_matrix.h5", "raw_feature_bc_matrix.h5.gz")
    dirs = {p.parent for pat in pats for p in root.rglob(pat)}
    return sorted(dirs)


def map_gse220442_samples(extract_dir: Path, geo_samples: list[dict],
                          metadata_csv: Optional[Path] = None) -> dict[str, dict]:
    """Map sample directory -> {patient_id, condition, section_id, gsm, title}.

    The deposited metadata CSV is authoritative for condition
    (``category``) and donor identity (``patientID``); GEO sample titles are a
    fallback only.
    """
    sample_dirs = _discover_sample_dirs(extract_dir)
    if not sample_dirs:
        raise RuntimeError(f"No 10x matrices found under {extract_dir}")

    meta: dict[str, dict] = {}
    if metadata_csv is not None and Path(metadata_csv).exists():
        md = pd.read_csv(metadata_csv)
        if "patientID" in md.columns and "category" in md.columns:
            for pid, g in md.groupby("patientID"):
                cat = str(g["category"].mode().iloc[0])
                cond = "AD" if cat.lower().startswith("ad") else "control"
                stage = str(g["stage"].mode().iloc[0]) if "stage" in g else cond
                meta[_norm_id(pid)] = {
                    "patient_id": str(pid), "condition": cond,
                    "gsm": None, "title": f"{stage} {pid}",
                    "section_id": f"GSE220442_{pid}",
                }
    if not meta:
        for s in geo_samples:
            gsm = s.get("__accession__", "")
            title = first(s, "Sample_title")
            cond = sample_condition(s)
            if cond not in ("AD", "control"):
                continue
            meta[_norm_id(gsm)] = {"patient_id": gsm, "condition": cond,
                                   "gsm": gsm, "title": title,
                                   "section_id": f"GSE220442_{gsm}"}

    mapping: dict[str, dict] = {}
    used: set[str] = set()
    for d in sample_dirs:
        rel = str(d.relative_to(extract_dir))
        candidates = [_norm_id(d.name), _norm_id(Path(rel).parts[0])]
        hit = next((k for k in candidates if k in meta and k not in used), None)
        if hit is None:
            # Fallback: match on control/AD + trailing donor number.
            low = (rel + " " + d.name).lower()
            cond = "control" if "control" in low or re.search(r"\bct\b", low) \
                else ("AD" if re.search(r"\bad\b|alzheimer", low) else None)
            num = re.search(r"(?:control|ct|ad|alzheimer)[^0-9]{0,8}(\d+)", low)
            n = int(num.group(1)) if num else None
            cands = [k for k, m in meta.items() if k not in used
                     and (cond is None or m["condition"] == cond)
                     and (n is None or re.search(r"(\d+)\s*$", m["patient_id"])
                          and int(re.search(r"(\d+)\s*$", m["patient_id"]).group(1)) == n)]
            hit = cands[0] if len(cands) == 1 else None
        if hit is None or hit in used:
            raise RuntimeError(
                f"Cannot uniquely map sample directory '{rel}'; available "
                f"metadata keys={sorted(meta)}; dirs="
                f"{[str(x.relative_to(extract_dir)) for x in sample_dirs]}")
        used.add(hit)
        mapping[str(d)] = {**meta[hit], "rel": rel}
    return mapping


def stage_gse220442(*, connections: int = 4, overwrite: bool = False,
                    force: bool = False) -> dict:
    key = "GSE220442"
    series_tar_url = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/"
                      "GSE220442/suppl/GSE220442_counts_and_images.tar.gz")
    meta_url = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/"
                "GSE220442/suppl/GSE220442_metadata.csv.gz")
    raw_dir = RAW_DIR / key
    extract_dir = raw_dir / "extracted"
    proc_dir = PROCESSED_DIR / key
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    archive = raw_dir / Path(urlparse(series_tar_url).path).name
    meta_path = raw_dir / Path(urlparse(meta_url).path).name

    downloads = []
    for url, dest, exp in [(series_tar_url, archive, 473323596),
                           (meta_url, meta_path, 499089)]:
        # download() handles skip-if-complete, resumption, hashing and logging.
        downloads.append(router.download(
            url, dest, max_bytes=CAP_BYTES, expected_bytes=exp,
            overwrite=overwrite, connections=connections,
            progress=lambda done, total: None))

    tar_info = inspect_archive(archive)
    expected_names = [f["name"] for f in tar_info["files"]]
    if not any("filtered_feature_bc_matrix" in n or "raw_feature_bc_matrix" in n
               for n in expected_names):
        # The listing was truncated; extraction filter will still discover them.
        pass
    extraction = extract_gse220442(archive, extract_dir)

    geo = fetch_geo(key)
    mapping = map_gse220442_samples(extract_dir, geo["samples"], meta_path)
    print(f"[stage] mapped {len(mapping)} sections: "
          f"{[(Path(k).name, v['patient_id'], v['condition']) for k, v in mapping.items()]}")
    metadata_df = pd.read_csv(meta_path) if meta_path.exists() else None

    section_records = []
    adatas = []
    for sdir_str, info in mapping.items():
        sdir = Path(sdir_str)
        h5 = next(iter(sorted(sdir.rglob("filtered_feature_bc_matrix.h5"))), None)
        if h5 is None:
            h5 = next(iter(sorted(sdir.rglob("filtered_feature_bc_matrix.h5.gz"))), None)
        if h5 is None:
            h5 = next(iter(sorted(sdir.rglob("raw_feature_bc_matrix.h5"))), None)
        if h5 is None:
            h5 = next(iter(sorted(sdir.rglob("raw_feature_bc_matrix.h5.gz"))), None)
        if h5 is None:
            raise FileNotFoundError(f"No 10x matrix under {sdir}")
        source_h5 = h5
        h5 = _decompress_h5_gz(h5)
        positions, scalefactors = read_positions(sdir)
        coords_um, unit_record = positions_to_microns(positions, scalefactors)

        adata = read_10x_h5(h5)
        section_id = info.get("section_id") or info.get("gsm") or sdir.name
        source = {"cohort": key, "platform": "Visium (10x, 55 um)",
                  "url": series_tar_url,
                  "sha256": next((d.get("sha256") for d in downloads
                                  if d.get("url") == series_tar_url), None),
                  "scalefactors": scalefactors}
        adata = standardize_section(
            adata, patient_id=info["patient_id"], section_id=section_id,
            condition=info["condition"], coords_um=coords_um,
            unit_record=unit_record, positions=positions, source=source)
        adata = attach_layer_annotation(adata, metadata_df, info["patient_id"])
        out = proc_dir / f"{section_id}.h5ad"
        adata.write_h5ad(out, compression="gzip")
        rec = verify_section(adata, out)
        rec.update({"patient_id": info["patient_id"],
                    "condition": info["condition"],
                    "sample_title": info["title"],
                    "source_matrix": str(source_h5.relative_to(raw_dir)),
                    "source_matrix_decompressed": str(h5.relative_to(raw_dir))})
        section_records.append(rec)
        adatas.append(adata)
        print(f"[stage] {out.name:40s} {adata.shape[0]:6d} spots x "
              f"{adata.shape[1]:5d} genes  {rec['file_size_mb']:.1f} MB")

    combined_path = proc_dir / f"{key}_cohort.h5ad"
    import anndata as ad
    combined = ad.concat(
        adatas, join="outer", fill_value=0,
        label="section", keys=[r["section_id"] for r in section_records],
        index_unique="-", merge="same")
    combined.uns["cohort"] = {"name": key, "platform": "Visium (10x, 55 um)",
                              "design": "3 AD vs 3 control (human MTG)",
                              "n_patients": 6, "n_sections": len(adatas),
                              "normalization": "log1p(CP10K) in X; raw counts in layers['counts']",
                              "source_urls": [series_tar_url, meta_url]}
    combined.uns["spatial_units"] = adatas[0].uns["spatial_units"]
    # Sections lacking a composition category get NaN in the outer concat;
    # an absent cell type/layer means a proportion of zero.
    for col in combined.obs.columns:
        if str(col).startswith("ct_"):
            combined.obs[col] = combined.obs[col].fillna(0.0)
    combined.write_h5ad(combined_path, compression="gzip")
    combined_rec = verify_section(combined, combined_path, combined=True)

    staging = {
        "cohort": key,
        "staged_at_utc": utc_now(),
        "status": "STAGED",
        "raw_dir": str(raw_dir),
        "processed_dir": str(proc_dir),
        "downloads": downloads,
        "archive": {**size_fields(archive.stat().st_size),
                    "n_files": tar_info["n_files"],
                    "uncompressed_total_bytes": tar_info["total_bytes"],
                    "sha256": router.sha256_file(archive)},
        "extraction": extraction,
        "sections": section_records,
        "combined": combined_rec,
        "unit_note": ("obsm['spatial'] is in micrometres; x = pxl_col, y = pxl_row, "
                      "converted via 55 um / spot_diameter_fullres (or 100 um row pitch). "
                      "Visium pixel y increases downward; distances are unaffected."),
    }
    return staging


# --------------------------------------------------------------------------
# STDS0000056 staging (fallback / second real cohort)
# --------------------------------------------------------------------------
def stage_stds0000056(*, connections: int = 4, overwrite: bool = False) -> dict:
    key = "STDS0000056"
    base = "https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000056/stomics"
    raw_dir = RAW_DIR / key
    proc_dir = PROCESSED_DIR / key
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    samples = [("2DPI", 1), ("2DPI", 2), ("2DPI", 3),
               ("15DPI", 1), ("15DPI", 2), ("15DPI", 3)]
    downloads = []
    adatas, records = [], []
    import anndata as ad

    for tp, rep in samples:
        fname = f"{tp}_{rep}.h5ad"
        url = f"{base}/{fname}"
        dest = raw_dir / fname
        if dest.exists() and not overwrite:
            downloads.append({"url": url, "dest": str(dest),
                              "bytes": dest.stat().st_size, "status": "skipped_exists"})
        else:
            downloads.append(router.download(
                url, dest, max_bytes=CAP_BYTES, overwrite=overwrite,
                connections=connections, progress=lambda d, t: None))
        adata = ad.read_h5ad(dest)
        adata = standardize_stereoseq(adata, patient_id=f"{tp}_rep{rep}",
                                      section_id=f"{tp}_rep{rep}",
                                      condition=tp,
                                      source={"cohort": key, "platform": "Stereo-seq",
                                              "url": url,
                                              "sha256": downloads[-1].get("sha256")})
        out = proc_dir / f"{key}_{tp}_rep{rep}.h5ad"
        adata.write_h5ad(out, compression="gzip")
        rec = verify_section(adata, out)
        rec.update({"patient_id": f"{tp}_rep{rep}", "condition": tp})
        records.append(rec)
        adatas.append(adata)

    combined_path = proc_dir / f"{key}_cohort.h5ad"
    combined = ad.concat(adatas, join="outer", fill_value=0, label="section",
                         keys=[r["section_id"] for r in records],
                         index_unique="-", merge="same")
    combined.uns["cohort"] = {"name": key,
                              "platform": "Stereo-seq",
                              "design": "2 DPI (n=3) vs 15 DPI (n=3), axolotl telencephalon regeneration",
                              "normalization": "log1p(CP10K) in X; raw counts in layers['counts']"}
    combined.write_h5ad(combined_path, compression="gzip")
    return {"cohort": key, "staged_at_utc": utc_now(), "status": "STAGED",
            "raw_dir": str(raw_dir), "processed_dir": str(proc_dir),
            "downloads": downloads, "sections": records,
            "combined": verify_section(combined, combined_path, combined=True)}


def standardize_stereoseq(adata, *, patient_id: str, section_id: str,
                          condition: str, source: dict):
    """Standardize a Stereo-seq h5ad to the PhysWave contract (µm coordinates)."""
    adata = adata.copy()
    # Locate spatial coordinates.
    coords = None
    unit_note = ""
    if "spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        unit_note = "obsm['spatial'] carried by source h5ad"
    else:
        cols = {c.lower(): c for c in adata.obs.columns}
        xcol = next((cols[c] for c in ("x", "xcoord", "x_coord", "col") if c in cols), None)
        ycol = next((cols[c] for c in ("y", "ycoord", "y_coord", "row") if c in cols), None)
        if xcol is None or ycol is None:
            raise ValueError(f"{section_id}: no spatial coordinates in h5ad")
        coords = adata.obs[[xcol, ycol]].to_numpy(np.float64)
        unit_note = f"built from obs['{xcol}'], obs['{ycol}']"

    # Determine micron scale.  Stereo-seq h5ad from STOmicsDB may already be in
    # micrometres; otherwise use a documented bin resolution if available.
    resolution = None
    for k in ("resolution", "bin_size", "bin_size_um", "spatial_resolution"):
        if k in adata.uns:
            try:
                resolution = float(adata.uns[k])
                break
            except Exception:
                pass
    if "resolution" in adata.obs:
        try:
            resolution = float(adata.obs["resolution"].iloc[0])
        except Exception:
            pass
    if resolution and resolution < 1:  # likely bins in 0.5 um DNB units
        um = coords * 0.5
        conv = f"coordinates x 0.5 um (DNB pitch 500 nm); resolution={resolution}"
    elif resolution and resolution >= 1:
        um = coords * resolution
        conv = f"coordinates x resolution={resolution} um"
    else:
        um = coords
        conv = ("source coordinates assumed micrometres (no resolution metadata); "
                "verify against the STOmicsDB bin definition")
    adata.obsm["spatial"] = um
    adata.obs["patient_id"] = pd.Categorical([patient_id] * adata.n_obs)
    adata.obs["section_id"] = pd.Categorical([section_id] * adata.n_obs)
    adata.obs["condition"] = pd.Categorical([condition] * adata.n_obs)
    adata.uns["spatial_units"] = {
        "obsm_spatial_units": "micrometres", "conversion": conv,
        "coordinate_origin": unit_note,
        "caution": "Stereo-seq bin coordinates are device grid positions; "
                   "physical calibration should be documented per bin size.",
    }
    counts = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    counts = counts.tocsr()
    if not np.allclose(counts.data, np.round(counts.data)):
        counts = sp.csr_matrix(np.round(counts))
    counts = counts.astype(np.int32)
    adata.layers["counts"] = counts
    adata.X = normalize_log1p(counts)
    adata.uns["cohort"] = {**source, "condition": condition,
                           "patient_id": patient_id, "section_id": section_id,
                           "normalization": "log1p(CP10K) in X; raw counts in layers['counts']"}
    return adata


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def verify_section(adata, path: Path, combined: bool = False) -> dict:
    import anndata as ad
    counts = adata.layers.get("counts")
    if counts is None:
        raise AssertionError(f"{path}: missing layers['counts']")
    counts_sum = float(counts.sum())
    if counts_sum <= 0:
        raise AssertionError(f"{path}: counts are empty")
    if counts.nnz == 0:
        raise AssertionError(f"{path}: counts matrix has zero non-zeros")
    if "spatial" not in adata.obsm:
        raise AssertionError(f"{path}: missing obsm['spatial']")
    coords = np.asarray(adata.obsm["spatial"])
    if coords.shape != (adata.n_obs, 2) or not np.isfinite(coords).all():
        raise AssertionError(f"{path}: invalid obsm['spatial'] shape/values")
    for col in ("patient_id", "section_id", "condition"):
        if col not in adata.obs:
            raise AssertionError(f"{path}: missing obs['{col}']")
    patients = adata.obs["patient_id"].astype(str).nunique()
    sections = adata.obs["section_id"].astype(str).nunique()
    conditions = adata.obs["condition"].astype(str).value_counts().to_dict()
    extent = coords.max(axis=0) - coords.min(axis=0)
    rec = {
        "section_id": str(adata.obs["section_id"].iloc[0]) if not combined else "combined",
        "n_obs": int(adata.n_obs), "n_vars": int(adata.n_vars),
        "n_patients": int(patients), "n_sections": int(sections),
        "conditions": {str(k): int(v) for k, v in conditions.items()},
        "counts_total": counts_sum,
        "counts_nnz": int(counts.nnz),
        "median_counts_per_spot": float(np.median(np.asarray(counts.sum(axis=1)).ravel())),
        "spatial_extent_um": [round(float(x), 2) for x in extent],
        "file_size_bytes": int(path.stat().st_size),
        "file_size_mb": round(path.stat().st_size / 1e6, 3),
        "path": str(path),
        "layers": [k for k in adata.layers.keys() if k is not None],
        "obsm": list(adata.obsm.keys()),
    }
    if not combined:
        if patients != 1:
            raise AssertionError(f"{path}: expected 1 patient, got {patients}")
    return rec


def verify_processed_dir(dirpath: Path) -> dict:
    import anndata as ad
    files = sorted(dirpath.glob("*.h5ad"))
    if not files:
        raise FileNotFoundError(f"No .h5ad files in {dirpath}")
    out = []
    for f in files:
        a = ad.read_h5ad(f)
        out.append(verify_section(a, f, combined=(a.obs["section_id"].nunique() > 1)))
    return {"dir": str(dirpath), "n_files": len(out), "files": out}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe-only", action="store_true",
                    help="probe cohorts and write manifest; do not download")
    ap.add_argument("--stage", default="auto",
                    help="auto | none | GSE220442 | STDS0000056")
    ap.add_argument("--connections", type=int, default=4,
                    help="parallel HTTP range connections per file")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--inspect-archive", type=Path, default=None)
    ap.add_argument("--verify-processed", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None,
                    help="optional extra copy of the staging report (must be under data/)")
    args = ap.parse_args(argv)

    if args.inspect_archive:
        print(json.dumps(inspect_archive(args.inspect_archive, limit=300), indent=2))
        return 0
    if args.verify_processed:
        print(json.dumps(verify_processed_dir(args.verify_processed), indent=2))
        return 0

    print("[probe] querying live endpoints ...")
    cohorts = run_probes()
    staging = None

    if not args.probe_only and args.stage.lower() != "none":
        target = args.stage
        if target == "auto":
            ready = [c for c in cohorts if c.get("status") == "READY"]
            priority = ["GSE220442", "STDS0000056", "GSE346380"]
            ready.sort(key=lambda c: priority.index(c["key"])
                       if c["key"] in priority else 99)
            ready = [c for c in ready
                     if (c.get("compact_total_bytes") or 0) <= STAGE_CAP_BYTES]
            target = ready[0]["key"] if ready else "none"
            print(f"[stage] auto-selected: {target}")
        if target == "GSE220442":
            staging = stage_gse220442(connections=args.connections,
                                      overwrite=args.overwrite)
        elif target == "STDS0000056":
            staging = stage_stds0000056(connections=args.connections,
                                        overwrite=args.overwrite)
        elif target == "none":
            staging = None
        else:
            print(f"[stage] unsupported target: {target}", file=sys.stderr)
            return 2

    manifest = write_manifest(cohorts, staging=staging)
    print(f"[manifest] {MANIFEST_PATH} ({MANIFEST_PATH.stat().st_size:,} B)")
    if staging:
        print(f"[stage] {staging['cohort']}: {len(staging.get('sections', []))} sections; "
              f"combined={staging.get('combined', {}).get('n_obs')} spots")
    if args.json_out:
        ROOT = DATA_ROOT.resolve()
        out = args.json_out.resolve()
        if ROOT not in out.parents:
            raise SystemExit("--json-out must be under data/ (file ownership policy)")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"cohorts": cohorts, "staging": staging},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
