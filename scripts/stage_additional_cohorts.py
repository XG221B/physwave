#!/usr/bin/env python
"""Stage additional multi-platform spatial cohorts for the PhysWave paper.

Cohorts handled here (in priority order)
----------------------------------------
1. ``GSE346380``  NanoString CosMx SMI, 6 FFPE lung sections (3 LUAD / 3 normal)
2. ``GSE348499``  10x Xenium, TNBC neoadjuvant-chemotherapy response (pCR vs RD)
3. ``STDS0000056`` Stereo-seq, axolotl telencephalon regeneration (2 DPI vs 15 DPI)

Every cohort is standardised to the same AnnData contract used by
``scripts/verify_and_stage_cohorts.py`` for GSE220442:

* ``obs['patient_id']``, ``obs['section_id']``, ``obs['condition']``
* ``obs['cell_type']`` when the deposited metadata actually carries annotations
  (it does not for GSE346380/GSE348499 -- nothing is invented here)
* ``obsm['spatial']`` in **physical micrometres**
* ``layers['counts']`` int32 raw counts, ``X`` = log1p(CP10K)
* ``uns['spatial_units']`` documents the exact px -> um conversion used

Downloads are resumable and use exponential backoff because the NCBI FTP
endpoint intermittently answers 403 under bursty access.

Usage
-----
    python scripts/stage_additional_cohorts.py --cohort GSE346380
    python scripts/stage_additional_cohorts.py --cohort GSE348499 --n-per-group 6
    python scripts/stage_additional_cohorts.py --cohort STDS0000056
    python scripts/stage_additional_cohorts.py --manifest-only

All paths are resolved against ``PHYSWAVE_ROOT`` (default: the repository root).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"
LOG_DIR = DATA_ROOT / "download_logs"
MANIFEST_PATH = PROJECT_ROOT / "results" / "dataset_manifest.json"

USER_AGENT = "PhysWave-data-router/1.0 (+https://github.com/physwave)"
RETRY_STATUS = {403, 408, 425, 429, 500, 502, 503, 504}
CHUNK = 1 << 20

# Policy caps (mirror results/dataset_manifest.json -> policy)
TOTAL_DOWNLOAD_CAP_BYTES = 6 * 1024**3
COHORT_CAP_BYTES = 3 * 1024**3
MIN_FREE_GB_AFTER_STAGE = 45.0


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def human_bytes(n: Optional[float]) -> str:
    if n is None:
        return "n/a"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def free_gb(path: Path | str) -> float:
    usage = shutil.disk_usage(str(path))
    return usage.free / 1024**3


def ensure_free_space(required_bytes: int, context: str = "") -> None:
    avail = shutil.disk_usage(str(DATA_ROOT)).free
    if avail - required_bytes < MIN_FREE_GB_AFTER_STAGE * 1024**3:
        raise RuntimeError(
            f"Refusing {context}: need {human_bytes(required_bytes)} but only "
            f"{human_bytes(avail)} free (reserve {MIN_FREE_GB_AFTER_STAGE} GB)."
        )


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return s


def append_log(record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "stage_additional_cohorts.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def gzip_ok(path: Path) -> bool:
    """True when the file is a readable gzip stream (full CRC check)."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(CHUNK):
                pass
        return True
    except Exception:
        return False


def h5_ok(path: Path) -> bool:
    try:
        import h5py

        with h5py.File(path, "r") as fh:
            _ = list(fh.keys())[:1]
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# downloader
# ---------------------------------------------------------------------------
def download_file(
    url: str,
    dest: Path,
    *,
    expected_bytes: Optional[int] = None,
    attempts: int = 8,
    base_delay: float = 4.0,
    max_delay: float = 120.0,
    session: Optional[requests.Session] = None,
    overwrite: bool = False,
) -> dict:
    """Resumable download with exponential backoff on NCBI rate limiting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    sess = session or make_session()

    if dest.exists() and not overwrite:
        size = dest.stat().st_size
        if expected_bytes is None or size == expected_bytes:
            return {"url": url, "path": str(dest), "size_bytes": size,
                    "status": "cached", "attempts": 0}

    delay = base_delay
    last_err = ""
    for attempt in range(1, attempts + 1):
        resume = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={resume}-"} if resume else {}
        try:
            with sess.get(url, headers=headers, stream=True, timeout=(30, 180)) as r:
                if r.status_code in (200, 206):
                    mode = "ab" if (r.status_code == 206 and resume) else "wb"
                    with open(part, mode) as fh:
                        for block in r.iter_content(CHUNK):
                            if block:
                                fh.write(block)
                    size = part.stat().st_size
                    if expected_bytes is not None and size != expected_bytes:
                        last_err = f"size mismatch {size} != {expected_bytes}"
                        delay = min(delay * 2, max_delay)
                        time.sleep(delay)
                        continue
                    if dest.exists():
                        dest.unlink()
                    os.replace(part, dest)
                    rec = {"url": url, "path": str(dest), "size_bytes": size,
                           "status": "downloaded", "attempts": attempt}
                    append_log(rec)
                    return rec
                last_err = f"HTTP {r.status_code}"
                if r.status_code not in RETRY_STATUS:
                    raise RuntimeError(f"{url}: HTTP {r.status_code}")
        except (requests.RequestException, OSError) as exc:  # noqa: PERF203
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            time.sleep(delay)
            delay = min(delay * 2, max_delay)

    raise RuntimeError(f"Download failed after {attempts} attempts: {url} ({last_err})")


def record_sha256(path: Path, url: str, extra: Optional[dict] = None) -> dict:
    digest = sha256_file(path)
    rec = {"file": path.name, "path": str(path), "size_bytes": path.stat().st_size,
           "sha256": digest, "url": url, "verified_at_utc": utc_now()}
    if extra:
        rec.update(extra)
    out = path.with_name(path.name + ".sha256.json")
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# ---------------------------------------------------------------------------
# AnnData helpers
# ---------------------------------------------------------------------------
def normalize_log1p(counts, target_sum: float = 1e4):
    import scipy.sparse as sp

    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    counts = counts.tocsr().astype(np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    totals[totals <= 0] = 1.0
    scale = (target_sum / totals).astype(np.float32)
    from scipy.sparse import diags

    Y = (diags(scale) @ counts).tocsr().astype(np.float32)
    Y.data = np.log1p(Y.data)
    return Y


def build_section(counts, var_names, var_df, coords_um, *, patient_id, section_id,
                  condition, obs_extra=None, uns_cohort=None, uns_units=None,
                  platform="", source_url=None, source_sha256=None):
    import anndata as ad
    import scipy.sparse as sp

    counts = sp.csr_matrix(counts).astype(np.int32)
    var = var_df.copy()
    var.index = pd.Index(var_names, name="gene_symbol")
    obs = pd.DataFrame(index=pd.Index(np.arange(counts.shape[0]).astype(str)))
    obs["patient_id"] = pd.Categorical([patient_id] * counts.shape[0])
    obs["section_id"] = pd.Categorical([section_id] * counts.shape[0])
    obs["condition"] = pd.Categorical([condition] * counts.shape[0])
    obs["sample_name"] = section_id
    obs["total_counts"] = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    if obs_extra is not None:
        for key, values in obs_extra.items():
            vals = np.asarray(values)
            if vals.dtype.kind in "OU":
                obs[key] = pd.Categorical(vals.astype(str))
            else:
                obs[key] = vals

    adata = ad.AnnData(X=normalize_log1p(counts), obs=obs, var=var)
    adata.layers["counts"] = counts
    adata.obsm["spatial"] = np.asarray(coords_um, dtype=np.float64)
    adata.uns["cohort"] = {
        "name": (uns_cohort or {}).get("name", section_id),
        "platform": platform,
        "condition": condition,
        "patient_id": patient_id,
        "section_id": section_id,
        "source_url": source_url,
        "source_sha256": source_sha256,
        "normalization": "log1p(CP10K) in X; raw counts in layers['counts']",
        **(uns_cohort or {}),
    }
    adata.uns["spatial_units"] = dict(uns_units or {})
    return adata


def adata_stats(adata) -> dict:
    counts = adata.layers["counts"]
    spatial = np.asarray(adata.obsm["spatial"])
    return {
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "counts_total": float(counts.sum()),
        "counts_nnz": int(counts.nnz),
        "median_counts_per_obs": float(np.median(np.asarray(counts.sum(axis=1)).ravel())),
        "spatial_extent_um": [float(np.ptp(spatial[:, 0])), float(np.ptp(spatial[:, 1]))],
        "spatial_x_um": [float(spatial[:, 0].min()), float(spatial[:, 0].max())],
        "spatial_y_um": [float(spatial[:, 1].min()), float(spatial[:, 1].max())],
        "cell_types": sorted(set(map(str, adata.obs["cell_type"]))) if "cell_type" in adata.obs else None,
    }


# ===========================================================================
# PRIORITY 1 -- GSE346380 (CosMx SMI)
# ===========================================================================
GSE346380_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE346nnn/GSE346380/suppl"
GSE346380_FILES = ["exprMat", "metadata", "fov_positions"]
# CosMx SMI 4250-px FOV pitch; used only to separate tissue sections, never to
# rescale coordinates (those come from the deposited *_global_mm columns).
COSMX_FOV_PITCH_PX = 4256


def _cosmx_path(name: str) -> Path:
    return RAW_ROOT / "GSE346380" / f"GSE346380_LA_HLT_{name}.csv.gz"


def stage_gse346380(overwrite: bool = False, condition_source: str = "markers") -> dict:
    raw_dir = RAW_ROOT / "GSE346380"
    out_dir = PROCESSED_ROOT / "GSE346380"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session()

    downloads = []
    for name in GSE346380_FILES:
        url = f"{GSE346380_BASE}/GSE346380_LA_HLT_{name}.csv.gz"
        dest = _cosmx_path(name)
        rec = download_file(url, dest, session=sess, overwrite=overwrite)
        downloads.append(rec)
        time.sleep(1.0)

    for name in GSE346380_FILES:
        p = _cosmx_path(name)
        if not gzip_ok(p):
            raise RuntimeError(f"Corrupt gzip: {p}")
    print(f"[GSE346380] raw files ok: "
          + ", ".join(f"{p.name}={human_bytes(p.stat().st_size)}" for p in map(_cosmx_path, GSE346380_FILES)))

    fov = pd.read_csv(_cosmx_path("fov_positions"))
    md = pd.read_csv(_cosmx_path("metadata"), low_memory=False)

    # --- pixel -> micron conversion, derived from the deposit itself --------
    ratio = (fov["x_global_mm"].to_numpy() * 1000.0) / fov["x_global_px"].to_numpy()
    um_per_px = float(np.median(ratio))
    if not np.allclose(ratio, um_per_px, rtol=1e-6):
        print(f"[GSE346380][warn] um/px not constant: min={ratio.min():.9f} max={ratio.max():.9f}")

    # --- section assignment -------------------------------------------------
    xs = fov.set_index("FOV")["x_global_px"].sort_values()
    groups: list[list[int]] = []
    cur = [int(xs.index[0])]
    for prev_fov, this_fov in zip(xs.index[:-1], xs.index[1:]):
        if xs[this_fov] - xs[prev_fov] > 7000:  # >1.6 FOV pitches == inter-section gap
            groups.append(cur)
            cur = [int(this_fov)]
        else:
            cur.append(int(this_fov))
    groups.append(cur)
    print(f"[GSE346380] {len(fov)} FOVs -> {len(groups)} x-clusters "
          f"(sizes {[len(g) for g in groups]})")
    fov_to_block: dict[int, int] = {}
    for i, g in enumerate(groups, start=1):
        for f in g:
            fov_to_block[f] = i
    if len(groups) != 6:
        print("[GSE346380][warn] expected 6 tissue sections; storing one merged section instead")

    # --- expression matrix (chunked, int32) ---------------------------------
    header = pd.read_csv(_cosmx_path("exprMat"), nrows=0)
    gene_cols = [c for c in header.columns if c not in ("fov", "cell_ID")]
    if header.columns.duplicated().any():
        raise RuntimeError("duplicate gene columns in exprMat")
    dtypes = {c: np.int32 for c in gene_cols}
    dtypes["fov"] = np.int32
    dtypes["cell_ID"] = np.int64

    import scipy.sparse as sp

    blocks, keys, offset = [], [], 0
    for chunk in pd.read_csv(_cosmx_path("exprMat"), dtype=dtypes, chunksize=5000):
        vals = chunk[gene_cols].to_numpy(dtype=np.int32, copy=False)
        idx = sp.csr_matrix(vals).tocoo()
        idx.row = idx.row + offset
        blocks.append(idx)
        keys.append(chunk[["fov", "cell_ID"]])
        offset += len(chunk)
    counts = sp.coo_matrix(
        (np.concatenate([b.data for b in blocks]),
         (np.concatenate([b.row for b in blocks]), np.concatenate([b.col for b in blocks]))),
        shape=(offset, len(gene_cols)),
    ).tocsr().astype(np.int32)
    keys = pd.concat(keys, ignore_index=True)
    print(f"[GSE346380] exprMat {counts.shape[0]} cells x {counts.shape[1]} genes, "
          f"nnz={counts.nnz}")

    # --- join metadata on (fov, cell_ID) ------------------------------------
    md = md.merge(keys, on=["fov", "cell_ID"], how="inner", validate="one_to_one")
    if len(md) != counts.shape[0]:
        raise RuntimeError(f"metadata/exprMat join lost rows: {len(md)} vs {counts.shape[0]}")
    # keep matrix row order = keys row order
    md = md.set_index(pd.Index(keys.index))

    x_px = md["CenterX_global_px"].to_numpy(dtype=np.float64)
    y_px = md["CenterY_global_px"].to_numpy(dtype=np.float64)
    coords_um = np.column_stack([x_px * um_per_px, y_px * um_per_px])

    units = {
        "obsm_spatial_units": "micrometres",
        "microns_per_pixel": um_per_px,
        "conversion": (
            "x_um = CenterX_global_px * um_per_px; y_um = CenterY_global_px * um_per_px; "
            "um_per_px = median(x_global_mm*1000 / x_global_px) from "
            "GSE346380_LA_HLT_fov_positions.csv.gz (CosMx SMI 4250-px FOV pitch)"
        ),
        "pixel_axes": ["CenterX_global_px (x)", "CenterY_global_px (y)"],
        "source_columns": ["metadata.CenterX_global_px", "metadata.CenterY_global_px"],
    }
    panel = str(md["Panel"].iloc[0]) if "Panel" in md.columns else ""

    var_df = pd.DataFrame({"gene_ids": gene_cols, "feature_types": "Gene Expression"},
                          index=gene_cols)

    obs_extra = {
        "cell_id_cosmx": md["cell"].astype(str).to_numpy(),
        "fov": md["fov"].to_numpy(),
        "cell_ID": md["cell_ID"].to_numpy(),
        "nCount_RNA": md["nCount_RNA"].to_numpy(),
        "nFeature_RNA": md["nFeature_RNA"].to_numpy(),
        "area_um2": md["Area.um2"].to_numpy() if "Area.um2" in md.columns else np.nan,
        "qcFlagsRNACounts": md["qcFlagsRNACounts"].astype(str).to_numpy(),
        "qcFlagsCellArea": md["qcFlagsCellArea"].astype(str).to_numpy(),
        "qcCellsFlagged": md["qcCellsFlagged"].astype(str).to_numpy(),
    }
    obs_index = pd.Index(md["cell"].astype(str), name="cell_id")

    blocks_out = []
    if len(groups) == 6:
        block_ids = np.array([fov_to_block[int(f)] for f in md["fov"].to_numpy()])
    else:
        block_ids = np.ones(len(md), dtype=int)

    markers = {
        "epithelial_tumor": ["EPCAM", "KRT8", "KRT18", "KRT19", "NKX2-1"],
        "alveolar_normal": ["SFTPC", "SFTPB", "AGER", "CLDN18"],
        "immune": ["PTPRC", "CD68", "CD3E"],
        "stromal": ["COL1A1", "COL1A2", "ACTA2"],
    }

    # --- per-block marker diagnostics (log1p CP10K means) -------------------
    gene_pos = {g: i for i, g in enumerate(gene_cols)}
    diag = {}
    for bid in sorted(set(block_ids.tolist())):
        mask = block_ids == bid
        sid = f"GSE346380_B{bid}" if len(groups) == 6 else "GSE346380_slide1"
        lognorm = normalize_log1p(counts[mask])
        row = {}
        for tag, genes in markers.items():
            present = [g for g in genes if g in gene_pos]
            if not present:
                row[tag] = None
                continue
            cols = [gene_pos[g] for g in present]
            row[tag] = float(np.asarray(lognorm[:, cols].mean()))
        diag[sid] = row

    # --- condition assignment ----------------------------------------------
    # The deposit has no cell-level sample/condition column.  Sections are
    # separated spatially, and the section identity (LUAD vs normal) is then
    # decided by canonical marker expression, never by position or by guess.
    # The rule is recorded verbatim in uns so it can be audited or overridden.
    if condition_source == "unknown" or len(groups) != 6:
        condition_of = {sid: "unknown" for sid in diag}
        rule = ("no condition labels deposited; condition_source='unknown' "
                "requested -> every section is labelled unknown")
    else:
        condition_of = {}
        for sid, row in diag.items():
            if row.get("epithelial_tumor") is None or row.get("alveolar_normal") is None:
                condition_of[sid] = "unknown"
                continue
            condition_of[sid] = ("LUAD" if row["epithelial_tumor"] > row["alveolar_normal"]
                                 else "Normal")
        n_luad = sum(v == "LUAD" for v in condition_of.values())
        n_norm = sum(v == "Normal" for v in condition_of.values())
        rule = (
            "No condition labels exist in any GEO-deposited file. Each spatial "
            "section is labelled LUAD when mean log1p(CP10K) over epithelial/tumour "
            "markers (EPCAM,KRT8,KRT18,KRT19,NKX2-1) exceeds the mean over alveolar "
            "markers (SFTPC,SFTPB,AGER,CLDN18), else Normal. Sections are defined by "
            "x-gap clustering of FOV positions (gap > 7000 px)."
        )
        if (n_luad, n_norm) != (3, 3):
            print(f"[GSE346380][warn] marker rule gives {n_luad} LUAD / {n_norm} Normal, "
                  "expected 3/3 from the series design")

    for bid in sorted(set(block_ids.tolist())):
        mask = block_ids == bid
        sid = f"GSE346380_B{bid}" if len(groups) == 6 else "GSE346380_slide1"
        cond = condition_of[sid]
        sub_counts = counts[mask]
        extra = {k: v[mask] for k, v in obs_extra.items()}
        extra["condition_inferred"] = np.full(int(mask.sum()), cond)
        adata = build_section(
            sub_counts, gene_cols, var_df, coords_um[mask],
            patient_id=sid, section_id=sid, condition=cond,
            obs_extra=extra, uns_units=units,
            platform="CosMx SMI (NanoString)", source_url=f"{GSE346380_BASE}/GSE346380_LA_HLT_exprMat.csv.gz",
            uns_cohort={
                "name": "GSE346380",
                "panel": panel,
                "n_fov": int(len(np.unique(md["fov"].to_numpy()[mask]))),
                "condition_source": condition_source if len(groups) == 6 else "unknown",
                "condition_rule": rule,
                "marker_means_log1p_cp10k": diag[sid],
                "condition_note": (
                    "GEO deposits one merged exprMat/metadata table for all six "
                    "specimens (single slide_ID); no per-cell sample or condition "
                    "column exists in exprMat, metadata, fov_positions, polygons or "
                    "transcripts. Spatial sections are separated by x-gap clustering "
                    "of FOV positions; section condition is marker-inferred and must "
                    "be cited as such."
                ),
            },
        )
        adata.obs.index = obs_index[mask]
        out = out_dir / f"{sid}.h5ad"
        adata.write_h5ad(out, compression="gzip")
        blocks_out.append((sid, out, adata))
        print(f"[GSE346380] wrote {out.name} [{cond}]: {adata.n_obs} cells, "
              f"{adata.n_vars} genes, extent={adata_stats(adata)['spatial_extent_um']}")

    # combined
    import anndata as ad

    combined = ad.concat([a for _, _, a in blocks_out], join="outer", merge="same")
    combined.obs_names_make_unique()
    combined.uns["cohort"] = {
        "name": "GSE346380", "platform": "CosMx SMI (NanoString)",
        "normalization": "log1p(CP10K) in X; raw counts in layers['counts']",
        "panel": panel,
        "condition_source": condition_source if len(groups) == 6 else "unknown",
        "condition_rule": rule,
        "condition_note": "per-section provenance in each section's uns['cohort']",
    }
    combined.uns["spatial_units"] = units
    combined_path = out_dir / "GSE346380_cohort.h5ad"
    combined.write_h5ad(combined_path, compression="gzip")
    print(f"[GSE346380] wrote {combined_path.name}: {combined.n_obs} cells")

    report = {
        "cohort": "GSE346380",
        "platform": "CosMx SMI (NanoString)",
        "panel": panel,
        "staged_at_utc": utc_now(),
        "raw_dir": str(raw_dir),
        "processed_dir": str(out_dir),
        "downloads": [record_sha256(Path(d["path"]), d["url"]) for d in downloads],
        "um_per_px": um_per_px,
        "n_fov": int(fov.shape[0]),
        "n_sections": len(blocks_out),
        "section_fovs": {sid: sorted(int(f) for f in np.unique(md["fov"].to_numpy()[block_ids == int(sid.split("_B")[1])]))
                         for sid, _, _ in blocks_out} if len(groups) == 6 else {},
        "sections": [
            {"section_id": sid, "path": str(p), **adata_stats(a)} for sid, p, a in blocks_out
        ],
        "combined": {"path": str(combined_path), "n_obs": int(combined.n_obs),
                     "n_vars": int(combined.n_vars),
                     "size_bytes": combined_path.stat().st_size},
        "cell_type_available": False,
        "condition_available": False,
        "condition_source": condition_source if len(groups) == 6 else "unknown",
        "condition_rule": rule,
        "condition_counts": {c: int(sum(v == c for v in condition_of.values()))
                             for c in sorted(set(condition_of.values()))},
        "marker_means_log1p_cp10k": diag,
        "limitations": [
            "GEO deposits a single merged matrix for all six specimens; no cell-level "
            "sample/condition annotation exists in any deposited file (exprMat, "
            "metadata, fov_positions, polygons, transcripts all lack a sample column).",
            "Section identities are marker-inferred (see condition_rule); they are NOT "
            "author-provided labels and must be described as such in the paper.",
            "No cell-type annotation is deposited (metadata has no cell_type column).",
        ],
    }
    (out_dir / "staging_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ===========================================================================
# PRIORITY 2 -- GSE348499 (Xenium)
# ===========================================================================
def _xenium_urls(gsm: str, title: str) -> dict:
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10073nnn/{gsm}/suppl"
    return {
        "matrix": f"{base}/{gsm}_{title}_cell_feature_matrix.h5",
        "cells": f"{base}/{gsm}_{title}_cells.parquet.gz",
    }


def _download_ncbi(url: str, dest: Path, sess, *, overwrite: bool,
                   connections: int = 4) -> dict:
    """NCBI throttles single streams to ~25 KB/s; parallel ranges are ~15x faster."""
    if dest.exists() and not overwrite:
        return {"url": url, "path": str(dest), "size_bytes": dest.stat().st_size,
                "status": "cached", "attempts": 0}
    try:
        import data_router as router

        probe = router.probe_remote(url, session=sess)
        rec = router.download_segmented(url, dest, probe=probe,
                                        connections=connections, session=sess,
                                        verify_hash=True)
        return {"url": url, "path": str(dest), "size_bytes": dest.stat().st_size,
                "status": "downloaded_segmented", "attempts": 1,
                "mb_per_sec": rec.get("mb_per_sec")}
    except Exception as exc:  # noqa: BLE001
        print(f"[download][warn] segmented failed ({exc}); single stream fallback")
        return download_file(url, dest, session=sess, overwrite=overwrite)


def _read_xenium_matrix(path: Path):
    import h5py
    import scipy.sparse as sp

    with h5py.File(path, "r") as f:
        shape = tuple(int(x) for x in f["matrix/shape"][:])
        data = f["matrix/data"][:]
        indices = f["matrix/indices"][:]
        indptr = f["matrix/indptr"][:]
        barcodes = [b.decode() if isinstance(b, bytes) else str(b) for b in f["matrix/barcodes"][:]]
        names = [b.decode() if isinstance(b, bytes) else str(b) for b in f["matrix/features/name"][:]]
        ftypes = [b.decode() if isinstance(b, bytes) else str(b) for b in f["matrix/features/feature_type"][:]]
    mat = sp.csc_matrix((data, indices, indptr), shape=shape)  # features x cells
    counts = mat.T.tocsr().astype(np.int32)
    if counts.shape != (len(barcodes), len(names)):
        raise RuntimeError(f"{path}: shape {counts.shape} vs barcodes {len(barcodes)} names {len(names)}")
    return counts, barcodes, names, ftypes


def _read_gz_parquet(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rb") as fh:
        buf = fh.read()
    return pd.read_parquet(io.BytesIO(buf))


def stage_gse348499(n_per_group: int = 6, overwrite: bool = False,
                    table: Optional[Path] = None) -> dict:
    table = table or (LOG_DIR / "gse348499_samples.txt")
    if not table.exists():
        raise FileNotFoundError(
            f"{table} missing; fetch GEO sample titles/outcomes first "
            "(see scripts note in README or data/download_logs).")
    meta = pd.read_csv(table, sep="\t", header=None,
                       names=["gsm", "title", "outcome"])
    meta["condition"] = np.where(meta["outcome"].str.contains("complete response", case=False),
                                 "pCR", "RD")
    meta["patient_id"] = meta["title"].astype(str)

    pcr = meta[meta.condition == "pCR"].head(n_per_group)
    rd = meta[meta.condition == "RD"].head(n_per_group)
    chosen = pd.concat([pcr, rd], ignore_index=True)
    print(f"[GSE348499] selected {len(pcr)} pCR + {len(rd)} RD patients "
          f"({', '.join(chosen.title)})")

    raw_dir = RAW_ROOT / "GSE348499"
    out_dir = PROCESSED_ROOT / "GSE348499"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session()

    units = {
        "obsm_spatial_units": "micrometres",
        "conversion": (
            "Xenium cells.parquet x_centroid / y_centroid are already reported in "
            "physical micrometres by the 10x Xenium pipeline; no scaling applied."
        ),
        "pixel_axes": ["x_centroid (x)", "y_centroid (y)"],
        "source_columns": ["cells.parquet.x_centroid", "cells.parquet.y_centroid"],
        "platform_note": "Xenium coordinate space is microns (not pixels).",
    }

    sections, downloads = [], []
    for _, row in chosen.iterrows():
        gsm, title, cond = row.gsm, str(row.title), row.condition
        sdir = raw_dir / f"{gsm}_{title}"
        sdir.mkdir(parents=True, exist_ok=True)
        urls = _xenium_urls(gsm, title)
        local = {}
        for kind, url in urls.items():
            dest = sdir / f"{gsm}_{title}_{'cell_feature_matrix.h5' if kind == 'matrix' else 'cells.parquet.gz'}"
            rec = _download_ncbi(url, dest, sess, overwrite=overwrite, connections=4)
            downloads.append(rec)
            local[kind] = dest
            time.sleep(0.8)
        if not h5_ok(local["matrix"]):
            raise RuntimeError(f"bad h5: {local['matrix']}")
        if not gzip_ok(local["cells"]):
            raise RuntimeError(f"bad gz: {local['cells']}")

        counts, barcodes, names, ftypes = _read_xenium_matrix(local["matrix"])
        cells = _read_gz_parquet(local["cells"])
        cells = cells.set_index("cell_id")
        missing = pd.Index(barcodes).difference(cells.index)
        if len(missing):
            raise RuntimeError(f"{gsm}: {len(missing)} barcodes absent from cells.parquet")
        cells = cells.reindex(barcodes)

        gene_mask = np.array([t == "Gene Expression" for t in ftypes])
        var_df = pd.DataFrame({"gene_ids": names, "feature_types": ftypes}, index=names)
        coords_um = cells[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
        sid = f"{gsm}_{title}"

        adata = build_section(
            counts, names, var_df, coords_um,
            patient_id=title, section_id=sid, condition=cond,
            obs_extra={
                "transcript_counts": cells["transcript_counts"].to_numpy(),
                "control_probe_counts": cells["control_probe_counts"].to_numpy(),
                "cell_area": cells["cell_area"].to_numpy(),
                "nucleus_area": cells["nucleus_area"].to_numpy(),
                "segmentation_method": cells["segmentation_method"].astype(str).to_numpy(),
                "gsm": np.full(counts.shape[0], gsm),
            },
            uns_units=units, platform="Xenium (10x)",
            source_url=urls["matrix"],
            uns_cohort={
                "name": "GSE348499", "gsm": gsm, "outcome": str(row.outcome),
                "n_gene_features": int(gene_mask.sum()),
            },
        )
        adata.obs.index = pd.Index(barcodes, name="cell_id")
        out = out_dir / f"{sid}.h5ad"
        adata.write_h5ad(out, compression="gzip")
        sections.append((sid, out, adata))
        print(f"[GSE348499] {sid} [{cond}] {adata.n_obs} cells x {adata.n_vars} features "
              f"extent={adata_stats(adata)['spatial_extent_um']}")

    import anndata as ad

    combined = ad.concat([a for _, _, a in sections], join="outer", merge="same")
    combined.obs_names_make_unique()  # 8-mer barcodes can collide across slides
    combined.uns["cohort"] = {
        "name": "GSE348499", "platform": "Xenium (10x)",
        "design": f"{len(pcr)} pCR vs {len(rd)} RD (subset of 44 patients)",
        "normalization": "log1p(CP10K) in X; raw counts in layers['counts']",
    }
    combined.uns["spatial_units"] = units
    combined_path = out_dir / "GSE348499_cohort.h5ad"
    combined.write_h5ad(combined_path, compression="gzip")

    report = {
        "cohort": "GSE348499",
        "platform": "Xenium (10x)",
        "staged_at_utc": utc_now(),
        "raw_dir": str(raw_dir),
        "processed_dir": str(out_dir),
        "downloads": [record_sha256(Path(d["path"]), d["url"]) for d in downloads],
        "n_pcr": int(len(pcr)), "n_rd": int(len(rd)),
        "patients": chosen[["gsm", "title", "condition"]].to_dict("records"),
        "sections": [{"section_id": sid, "path": str(p), **adata_stats(a)}
                     for sid, p, a in sections],
        "combined": {"path": str(combined_path), "n_obs": int(combined.n_obs),
                     "n_vars": int(combined.n_vars),
                     "size_bytes": combined_path.stat().st_size},
        "cell_type_available": False,
        "limitations": [
            "cell_type annotations are inside the 129 GB RAW tar only; not staged.",
            "Coordinates are microns as shipped by Xenium; no conversion needed.",
        ],
    }
    (out_dir / "staging_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ===========================================================================
# PRIORITY 3 -- STDS0000056 (Stereo-seq)
# ===========================================================================
STDS_BASE = "https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000056/stomics"
STDS_FILES = {
    "2DPI": ["2DPI_1.h5ad", "2DPI_2.h5ad", "2DPI_3.h5ad"],
    "15DPI": ["15DPI_1.h5ad", "15DPI_2.h5ad", "15DPI_3.h5ad"],
}
# Interleave timepoints so a partial transfer still yields a balanced subset.
STDS_ORDER = ["2DPI_1.h5ad", "15DPI_1.h5ad", "2DPI_2.h5ad",
              "15DPI_2.h5ad", "2DPI_3.h5ad", "15DPI_3.h5ad"]


def standardize_stereoseq(adata, *, patient_id: str, section_id: str,
                          condition: str, source: dict) -> object:
    """Convert a raw Stereo-seq h5ad to the project contract (µm coordinates)."""
    import anndata as ad

    a = adata
    obs = a.obs
    batch = str(obs["Batch"].iloc[0])
    if obs["Batch"].astype(str).nunique() != 1 or batch not in a.uns:
        raise ValueError(f"{section_id}: expected one ARTISTA batch with its segmentation record")
    chip = batch.split("_", 3)[-1]
    if not chip.startswith(("FP2", "SS2")):
        raise ValueError(f"{section_id}: verify the chip pitch for {chip}")
    # STOmics geftools parseResolutin maps both chip series to 500 nm per DNB.
    # The deposited registration only rotates/translates the native GEM coordinates.
    grid = np.asarray(a.obsm["X_spatial"], dtype=float)
    registered = np.asarray(a.obsm["spatial"], dtype=float)
    grid_centered = grid - grid.mean(axis=0)
    registered_centered = registered - registered.mean(axis=0)
    u, _, vt = np.linalg.svd(grid_centered.T @ registered_centered)
    error = np.linalg.norm(grid_centered @ (u @ vt) - registered_centered, axis=1).max()
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError(f"{section_id}: deposited registration changes distances ({error:g} grid units)")
    pitch_um = 0.5
    coords = registered * pitch_um
    conv = f"Registered ARTISTA cell positions in DNB grid units x {pitch_um} um ({chip})"

    # The CNGB deposit stores log-normalised values in .X and the true integer
    # counts in layers['counts']; never treat .X as counts.
    if "counts" not in a.layers:
        raise ValueError(f"{section_id}: the ARTISTA raw counts layer is missing")
    counts = a.layers["counts"]
    counts_source = "layers['counts'] (raw integer counts as deposited)"
    import scipy.sparse as sp

    if not sp.issparse(counts):
        counts = sp.csr_matrix(np.asarray(counts))
    counts = counts.tocsr()
    values = counts.data
    if not (np.isfinite(values).all() and (values >= 0).all()
            and (values <= np.iinfo(np.int32).max).all() and np.equal(values, np.floor(values)).all()):
        raise ValueError(f"{section_id}: invalid raw count in ARTISTA counts layer")
    counts = counts.astype(np.int32)

    # Slide identity is carried by obs['Batch'] (one slide per deposited file).
    obs_new = pd.DataFrame(index=a.obs_names.copy())
    obs_new["patient_id"] = pd.Categorical([batch] * a.n_obs)
    obs_new["section_id"] = pd.Categorical([section_id] * a.n_obs)
    obs_new["condition"] = pd.Categorical([condition] * a.n_obs)
    obs_new["sample_name"] = section_id
    obs_new["total_counts"] = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    obs_new["batch"] = pd.Categorical(obs["Batch"].astype(str).to_numpy())
    for col in ("Annotation", "cell_type", "annotation", "cluster", "celltype"):
        if col in obs.columns:
            obs_new["cell_type"] = pd.Categorical(obs[col].astype(str).to_numpy())
            break
    for col in ("seurat_clusters", "spatial_leiden_e30_s8", "inj_uninj",
                "D_V", "inj_M_L"):
        if col in obs.columns:
            obs_new[col] = pd.Categorical(obs[col].astype(str).to_numpy())

    out = ad.AnnData(X=normalize_log1p(counts), obs=obs_new, var=a.var.copy())
    out.var_names_make_unique()
    out.layers["counts"] = counts
    out.obsm["spatial"] = coords.astype(np.float64)
    out.obsm["spatial_alt"] = grid * pitch_um
    out.uns["spatial_units"] = {
        "obsm_spatial_units": "micrometres",
        "conversion": conv, "chip_serial": chip, "dnb_pitch_um": pitch_um,
        "registration_max_error_grid_units": float(error),
        "source": "STOmics/geftools 91998d84, utils.cpp parseResolutin",
        "pixel_axes": ["spatial[:,0] (x)", "spatial[:,1] (y)"],
        "counts_source": counts_source,
    }
    out.uns["cohort"] = {
        "name": "STDS0000056", "platform": "Stereo-seq", "condition": condition,
        "patient_id": patient_id, "section_id": section_id,
        "normalization": "log1p(CP10K) in X; raw counts in layers['counts']",
        **source,
    }
    return out


def _download_stds(url: str, dest: Path, sess, *, overwrite: bool, connections: int) -> dict:
    """CNGB throttles single streams hard (~40 KB/s); use parallel ranges."""
    if dest.exists() and not overwrite:
        return {"url": url, "path": str(dest), "size_bytes": dest.stat().st_size,
                "status": "cached", "attempts": 0}
    try:
        import data_router as router  # sibling script, same directory

        probe = router.probe_remote(url, session=sess)
        rec = router.download_segmented(url, dest, probe=probe, connections=connections,
                                        session=sess, verify_hash=True)
        return {"url": url, "path": str(dest), "size_bytes": dest.stat().st_size,
                "status": "downloaded_segmented", "attempts": 1,
                "mb_per_sec": rec.get("mb_per_sec")}
    except Exception as exc:  # noqa: BLE001
        print(f"[STDS0000056][warn] segmented download failed ({exc}); "
              "falling back to single stream")
        return download_file(url, dest, session=sess, overwrite=overwrite,
                             attempts=6, base_delay=5.0)


def stage_stds0000056(timepoints: Iterable[str] = ("2DPI", "15DPI"),
                      overwrite: bool = False, max_free_gb_check: bool = True, connections: int = 16) -> dict:
    import anndata as ad

    raw_dir = RAW_ROOT / "STDS0000056"
    out_dir = PROCESSED_ROOT / "STDS0000056"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session()

    wanted = {f for tp in timepoints for f in STDS_FILES[tp]}
    files = [f for f in STDS_ORDER if f in wanted]
    total = 0
    downloads, failures, sections = [], [], []
    # Download and standardise one slide at a time: a slow or partial transfer
    # still leaves every completed slide staged.
    for fn in files:
        url = f"{STDS_BASE}/{fn}"
        dest = raw_dir / fn
        tp = fn.split("_")[0]
        sid = f"STDS0000056_{fn.replace('.h5ad', '')}"
        print(f"[STDS0000056] fetching {fn}", flush=True)
        try:
            _download_stds(url, dest, sess, overwrite=overwrite, connections=connections)
            downloads.append(record_sha256(dest, url))
            if not h5_ok(dest):
                raise RuntimeError(f"not a readable h5ad: {dest}")
            total += dest.stat().st_size
            print(f"[STDS0000056] {fn} ok ({human_bytes(dest.stat().st_size)})", flush=True)

            raw = ad.read_h5ad(dest)
            a = standardize_stereoseq(raw, patient_id=fn.replace(".h5ad", ""),
                                      section_id=sid, condition=tp,
                                      source={"source_file": fn,
                                              "source_sha256": downloads[-1]["sha256"]})
            out = out_dir / f"{sid}.h5ad"
            a.write_h5ad(out, compression="gzip")
            sections.append((sid, out, a))
            print(f"[STDS0000056] {sid} [{tp}] {a.n_obs} cells x {a.n_vars} genes "
                  f"extent={adata_stats(a)['spatial_extent_um']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[STDS0000056][error] {fn}: {exc}", flush=True)
            failures.append({"file": fn, "error": f"{type(exc).__name__}: {exc}"})
    if total > COHORT_CAP_BYTES:
        print(f"[STDS0000056][warn] cohort exceeds 3 GB cap: {human_bytes(total)}")
    if not sections:
        raise RuntimeError(f"STDS0000056: no slides staged; failures={failures}")

    combined = ad.concat([a for _, _, a in sections], join="outer", merge="same")
    combined.obs_names_make_unique()
    combined.uns["cohort"] = {
        "name": "STDS0000056", "platform": "Stereo-seq",
        "design": "axolotl telencephalon regeneration, 2 DPI vs 15 DPI (3 slides each)",
        "normalization": "log1p(CP10K) in X; raw counts in layers['counts']",
    }
    combined.uns["spatial_units"] = {"obsm_spatial_units": "micrometres", "dnb_pitch_um": 0.5,
                                     "conversion": "Section-specific registered DNB coordinates x 0.5 um"}
    combined_path = out_dir / "STDS0000056_cohort.h5ad"
    combined.write_h5ad(combined_path, compression="gzip")

    report = {
        "cohort": "STDS0000056",
        "platform": "Stereo-seq",
        "staged_at_utc": utc_now(),
        "raw_dir": str(raw_dir), "processed_dir": str(out_dir),
        "downloads": downloads,
        "total_download_bytes": total,
        "sections": [{"section_id": sid, "path": str(p), "spatial_calibration": a.uns["spatial_units"], **adata_stats(a)}
                     for sid, p, a in sections],
        "combined": {"path": str(combined_path), "n_obs": int(combined.n_obs),
                     "n_vars": int(combined.n_vars),
                     "size_bytes": combined_path.stat().st_size},
        "cell_type_available": any("cell_type" in a.obs for _, _, a in sections),
        "failures": failures,
    }
    (out_dir / "staging_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ===========================================================================
# manifest
# ===========================================================================
def update_manifest(reports: list[dict], path: Path = MANIFEST_PATH) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.setdefault("additional_staging", [])
    by_key = {r["cohort"]: r for r in manifest["additional_staging"]}
    for r in reports:
        by_key[r["cohort"]] = r
    manifest["additional_staging"] = list(by_key.values())

    staged = {r["cohort"] for r in manifest["additional_staging"] if r.get("sections")}
    for c in manifest.get("cohorts", []):
        if c.get("key") in staged:
            c["status"] = "STAGED"
            c["status_reason"] = "staged by scripts/stage_additional_cohorts.py"
            c["staged_processed_dir"] = str(PROCESSED_ROOT / c["key"])

    usage = shutil.disk_usage(str(DATA_ROOT))
    manifest["storage"] = {
        "path": str(DATA_ROOT),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "free_gb": round(usage.free / 1024**3, 3),
    }
    manifest["generated_at_utc"] = utc_now()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    print(f"[manifest] updated {path} (cohorts: {sorted(staged)})")
    return manifest


# ===========================================================================
# CLI
# ===========================================================================
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", nargs="*", default=None,
                    choices=["GSE346380", "GSE348499", "STDS0000056"])
    ap.add_argument("--n-per-group", type=int, default=6)
    ap.add_argument("--cosmx-condition-source", default="markers",
                    choices=["markers", "unknown"],
                    help="GSE346380 has no deposited condition column; 'markers' "
                         "assigns LUAD/Normal per spatial section from canonical "
                         "marker means (recorded in uns), 'unknown' leaves them blank.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args(argv)

    reports = []
    if args.manifest_only:
        for key in ("GSE346380", "GSE348499", "STDS0000056"):
            rp = PROCESSED_ROOT / key / "staging_report.json"
            if rp.exists():
                reports.append(json.loads(rp.read_text(encoding="utf-8")))
        update_manifest(reports)
        return 0

    targets = args.cohort or ["GSE346380"]
    if "GSE346380" in targets:
        print("=" * 70, "\nPRIORITY 1: GSE346380 (CosMx SMI)\n" + "=" * 70)
        reports.append(stage_gse346380(
            overwrite=args.overwrite,
            condition_source=args.cosmx_condition_source))
    if "GSE348499" in targets:
        print("=" * 70, "\nPRIORITY 2: GSE348499 (Xenium)\n" + "=" * 70)
        reports.append(stage_gse348499(n_per_group=args.n_per_group,
                                       overwrite=args.overwrite))
    if "STDS0000056" in targets:
        if free_gb(DATA_ROOT) < MIN_FREE_GB_AFTER_STAGE + 3.0:
            print(f"[STDS0000056] skipped: only {free_gb(DATA_ROOT):.1f} GB free")
        else:
            print("=" * 70, "\nPRIORITY 3: STDS0000056 (Stereo-seq)\n" + "=" * 70)
            reports.append(stage_stds0000056(overwrite=args.overwrite))

    if reports:
        update_manifest(reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
