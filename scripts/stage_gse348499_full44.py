#!/usr/bin/env python
"""Stage all 44 GSE348499 Xenium TNBC patients (25 pCR / 19 RD) for PhysWave v2.0.

What this script guarantees
---------------------------
* Resumable, retry-backed HTTP downloads of
  ``<gsm>_<patient>_cell_feature_matrix.h5`` and ``<gsm>_<patient>_cells.parquet.gz``
  into ``data/raw/GSE348499/<gsm>_<patient>/``.  Existing files are reused only
  when they pass a full integrity check (``h5_ok`` / ``gzip_ok``); invalid
  leftovers are renamed (never silently overwritten) and re-fetched.
* One standardised per-section ``.h5ad`` per patient in
  ``data/processed/GSE348499_full44/``, identical in schema to the v0.1.0
  ``data/processed/GSE348499/*.h5ad`` files (built with the same
  ``build_section`` helper: ``layers['counts']`` int32, ``X`` log1p(CP10K),
  ``obsm['spatial']`` in micrometres, ``obs['patient_id'|'section_id'|'condition']``,
  ``uns['spatial_units']``).
* The 12 already-built v0.1.0 sections are copied into the new directory after
  a readability/schema check; the originals are never modified or deleted.
* **No merged multi-patient .h5ad is ever written.**  Patients are processed
  one at a time with ``gc.collect()`` between them and a hard peak-RSS check
  (< 2 GiB).
* A strict RFC-8259 JSON manifest at
  ``results/v2_gse348499_full44_manifest.json`` with all 44 patients, raw-file
  SHA-256 / bytes / decimal MB, h5ad paths, total cells and the common
  biological-gene count.
* D: free space is checked before every patient; the run aborts cleanly below
  10 GB free.

Usage
-----
    python scripts/stage_gse348499_full44.py
    python scripts/stage_gse348499_full44.py --verify   # verify existing output only

All paths resolve against ``PHYSWAVE_ROOT`` (default: the repository root).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stage_additional_cohorts as sac  # noqa: E402
from stage_additional_cohorts import (  # noqa: E402
    _download_ncbi,
    _read_gz_parquet,
    _read_xenium_matrix,
    _xenium_urls,
    adata_stats,
    build_section,
    gzip_ok,
    h5_ok,
    human_bytes,
    make_session,
    record_sha256,
    utc_now,
)

PROJECT_ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"
LOG_DIR = DATA_ROOT / "download_logs"
RESULTS_DIR = PROJECT_ROOT / "results"

COHORT = "GSE348499"
PLATFORM = "Xenium (10x)"
RAW_DIR = RAW_ROOT / COHORT
LEGACY_DIR = PROCESSED_ROOT / COHORT
OUT_DIR = PROCESSED_ROOT / f"{COHORT}_full44"
SAMPLES_TABLE = LOG_DIR / "gse348499_samples.txt"
MANIFEST_PATH = RESULTS_DIR / "v2_gse348499_full44_manifest.json"
PARTIAL_MANIFEST_PATH = RESULTS_DIR / "v2_gse348499_full44_manifest.partial.json"
LOG_JSONL = LOG_DIR / "v2_gse348499_full44.jsonl"

N_PATIENTS = 44
N_PCR = 25
N_RD = 19
MIN_FREE_GB = 10.0
PEAK_RSS_LIMIT_BYTES = 2 * 1024**3  # strict < 2 GiB
DOWNLOAD_ATTEMPTS = 4
DOWNLOAD_RETRY_DELAY = 10.0
DOWNLOAD_CONNECTIONS = 4

# Identical to scripts/stage_additional_cohorts.stage_gse348499 so that the
# rebuilt h5ad files match the v0.1.0 schema byte-for-byte in structure.
SPATIAL_UNITS = {
    "obsm_spatial_units": "micrometres",
    "conversion": (
        "Xenium cells.parquet x_centroid / y_centroid are already reported in "
        "physical micrometres by the 10x Xenium pipeline; no scaling applied."
    ),
    "pixel_axes": ["x_centroid (x)", "y_centroid (y)"],
    "source_columns": ["cells.parquet.x_centroid", "cells.parquet.y_centroid"],
    "platform_note": "Xenium coordinate space is microns (not pixels).",
}


def _normalize_log1p_inplace(counts, target_sum: float = 1e4):
    """Numerically identical to ``stage_additional_cohorts.normalize_log1p``.

    The shipped helper builds ``diags(scale) @ counts``, which materialises a
    second float32 copy of the whole matrix (~500 MB for a large Xenium slide).
    Row scaling can be applied in place to the float32 copy instead, which
    halves the normalisation peak while producing bit-identical values
    (one float32 multiply per non-zero, then ``log1p``).
    """
    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    counts = counts.tocsr()
    if counts.data.dtype != np.float32:
        counts = counts.astype(np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    totals[totals <= 0] = 1.0
    scale = (target_sum / totals).astype(np.float32)
    counts.data *= np.repeat(scale, np.diff(counts.indptr))
    np.log1p(counts.data, out=counts.data)
    return counts


class InsufficientSpace(RuntimeError):
    """Abort condition: D: free space fell below the 10 GB floor."""


class MemoryBudgetExceeded(RuntimeError):
    """Abort condition: peak RSS crossed the 2 GiB budget."""


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def free_gb(path: Path | str = DATA_ROOT) -> float:
    return shutil.disk_usage(str(path)).free / 1024**3


def assert_free_space(context: str) -> None:
    gb = free_gb()
    if gb < MIN_FREE_GB:
        raise InsufficientSpace(
            f"aborting before {context}: only {gb:.2f} GB free on D: "
            f"(floor {MIN_FREE_GB:.0f} GB)"
        )


def peak_rss_bytes() -> int:
    """Peak working-set bytes for this process (Windows peak_wset when available)."""
    import psutil

    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def log_event(record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with open(LOG_JSONL, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def mb_decimal(n_bytes: int) -> float:
    return round(int(n_bytes) / 1e6, 6)


def read_samples() -> pd.DataFrame:
    if not SAMPLES_TABLE.exists():
        raise FileNotFoundError(f"sample table missing: {SAMPLES_TABLE}")
    meta = pd.read_csv(SAMPLES_TABLE, sep="\t", header=None,
                       names=["gsm", "title", "outcome"], dtype=str)
    meta = meta.dropna(subset=["gsm", "title"]).reset_index(drop=True)
    meta["patient_id"] = meta["title"].astype(str)
    meta["condition"] = np.where(
        meta["outcome"].str.contains("complete response", case=False, na=False),
        "pCR", "RD")
    if len(meta) != N_PATIENTS:
        raise RuntimeError(f"expected {N_PATIENTS} rows in {SAMPLES_TABLE}, got {len(meta)}")
    if meta["gsm"].duplicated().any():
        raise RuntimeError("duplicate GSM ids in sample table")
    if meta["patient_id"].duplicated().any():
        raise RuntimeError("duplicate patient ids in sample table")
    counts = meta["condition"].value_counts().to_dict()
    if counts.get("pCR") != N_PCR or counts.get("RD") != N_RD:
        raise RuntimeError(
            f"expected {N_PCR} pCR / {N_RD} RD, got {counts}")
    return meta


# ---------------------------------------------------------------------------
# h5ad validation
# ---------------------------------------------------------------------------
REQUIRED_OBS = ("patient_id", "section_id", "condition")


def h5ad_summary(path: Path) -> dict:
    """Load an .h5ad in backed mode and verify the v2 contract.

    Raises on any schema violation.  Only ``var`` / ``obs`` metadata is read,
    so this stays cheap even for large sections.
    """
    import anndata as ad

    adata = ad.read_h5ad(path, backed="r")
    try:
        if adata.n_obs <= 0 or adata.n_vars <= 0:
            raise RuntimeError(f"{path}: empty matrix {adata.shape}")
        if "counts" not in adata.layers:
            raise RuntimeError(f"{path}: missing layers['counts']")
        if adata.layers["counts"].shape != adata.shape:
            raise RuntimeError(f"{path}: layers['counts'] shape != X shape")
        if "spatial" not in adata.obsm:
            raise RuntimeError(f"{path}: missing obsm['spatial']")
        spatial = np.asarray(adata.obsm["spatial"])
        if spatial.ndim != 2 or spatial.shape[1] != 2 or spatial.shape[0] != adata.n_obs:
            raise RuntimeError(f"{path}: bad obsm['spatial'] shape {spatial.shape}")
        if not np.isfinite(spatial).all():
            raise RuntimeError(f"{path}: non-finite spatial coordinates")
        for col in REQUIRED_OBS:
            if col not in adata.obs.columns:
                raise RuntimeError(f"{path}: missing obs['{col}']")
        cond_col = adata.obs["condition"]
        if hasattr(cond_col, "cat"):
            conditions = sorted(map(str, cond_col.cat.categories))
        else:
            conditions = sorted(map(str, pd.unique(cond_col)))
        if not set(conditions) <= {"pCR", "RD"} or not conditions:
            raise RuntimeError(f"{path}: bad condition categories {conditions}")
        if "spatial_units" not in adata.uns:
            raise RuntimeError(f"{path}: missing uns['spatial_units']")
        if str(adata.uns["spatial_units"].get("obsm_spatial_units", "")) != "micrometres":
            raise RuntimeError(f"{path}: uns['spatial_units'] is not micrometres")

        var = adata.var
        if "feature_types" not in var.columns:
            raise RuntimeError(f"{path}: missing var['feature_types']")
        bio_mask = np.asarray(var["feature_types"].astype(str) == "Gene Expression")
        bio_genes = [str(g) for g in var.index[bio_mask]]
        patient_ids = sorted(set(map(str, adata.obs["patient_id"].astype(str))))
        section_ids = sorted(set(map(str, adata.obs["section_id"].astype(str))))

        return {
            "n_cells": int(adata.n_obs),
            "n_genes_total": int(adata.n_vars),
            "n_bio_genes": int(bio_mask.sum()),
            "conditions": conditions,
            "patient_ids": patient_ids,
            "section_ids": section_ids,
            "bio_genes": bio_genes,
            "spatial_extent_um": [float(np.ptp(spatial[:, 0])),
                                  float(np.ptp(spatial[:, 1]))],
        }
    finally:
        adata.file.close()


def expected_cells_from_matrix(matrix_path: Path) -> int:
    """Cell count from the h5 matrix header only (no payload read)."""
    import h5py

    with h5py.File(matrix_path, "r") as fh:
        shape = tuple(int(x) for x in fh["matrix/shape"][:])
    return int(shape[1])


# ---------------------------------------------------------------------------
# raw download
# ---------------------------------------------------------------------------
def download_with_retry(url: str, dest: Path, sess: requests.Session) -> str:
    delay = DOWNLOAD_RETRY_DELAY
    last_err: Optional[str] = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            rec = _download_ncbi(url, dest, sess, overwrite=False,
                                 connections=DOWNLOAD_CONNECTIONS)
            if dest.exists() and dest.stat().st_size > 0:
                return str(rec.get("status", "downloaded"))
            last_err = "downloader returned but no non-empty file exists"
        except Exception as exc:  # noqa: BLE001 - network failures are retried
            last_err = f"{type(exc).__name__}: {exc}"
        print(f"[download][retry {attempt}/{DOWNLOAD_ATTEMPTS}] {dest.name}: {last_err}")
        if attempt < DOWNLOAD_ATTEMPTS:
            time.sleep(delay)
            delay = min(delay * 2, 120.0)
    raise RuntimeError(f"download failed after {DOWNLOAD_ATTEMPTS} attempts: {url} ({last_err})")


def stage_raw(row: pd.Series, sess: requests.Session) -> tuple[dict, list[dict]]:
    """Ensure both raw files for one patient exist, are intact, and are hashed."""
    gsm, title = str(row["gsm"]), str(row["title"])
    sdir = RAW_DIR / f"{gsm}_{title}"
    sdir.mkdir(parents=True, exist_ok=True)
    urls = _xenium_urls(gsm, title)
    specs = (
        ("matrix", "cell_feature_matrix.h5", urls["matrix"], h5_ok),
        ("cells", "cells.parquet.gz", urls["cells"], gzip_ok),
    )

    local: dict[str, Path] = {}
    records: list[dict] = []
    for kind, suffix, url, checker in specs:
        dest = sdir / f"{gsm}_{title}_{suffix}"
        status = "cached"
        if dest.exists() and not checker(dest):
            bad = dest.with_name(dest.name + f".invalid-{int(time.time())}")
            os.replace(dest, bad)
            print(f"[raw][warn] {dest.name} failed integrity check; moved to {bad.name}")
            status = "redownloaded_invalid"
        if not dest.exists():
            assert_free_space(f"downloading {dest.name}")
            status = download_with_retry(url, dest, sess)
        if not checker(dest):
            raise RuntimeError(f"integrity check failed after download: {dest}")

        sha = record_sha256(dest, url)
        rec = {
            "gsm": gsm,
            "patient_id": title,
            "kind": kind,
            "file": dest.name,
            "path": str(dest),
            "url": url,
            "bytes": int(sha["size_bytes"]),
            "mb": mb_decimal(sha["size_bytes"]),
            "sha256": sha["sha256"],
            "status": status,
            "integrity": "ok",
            "checked_at_utc": utc_now(),
        }
        records.append(rec)
        log_event(rec)
        local[kind] = dest
        print(f"[raw] {gsm} {kind}: {status} {human_bytes(rec['bytes'])} "
              f"({rec['mb']:.3f} MB) sha256={rec['sha256'][:12]}...")
        time.sleep(0.5)
    return local, records


# ---------------------------------------------------------------------------
# h5ad build / copy
# ---------------------------------------------------------------------------
def build_h5ad(row: pd.Series, matrix_path: Path, cells_path: Path) -> Path:
    """Rebuild one section exactly like stage_additional_cohorts.stage_gse348499."""
    gsm, title = str(row["gsm"]), str(row["title"])
    counts, barcodes, names, ftypes = _read_xenium_matrix(matrix_path)
    cells = _read_gz_parquet(cells_path).set_index("cell_id")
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
        patient_id=title, section_id=sid, condition=str(row["condition"]),
        obs_extra={
            "transcript_counts": cells["transcript_counts"].to_numpy(),
            "control_probe_counts": cells["control_probe_counts"].to_numpy(),
            "cell_area": cells["cell_area"].to_numpy(),
            "nucleus_area": cells["nucleus_area"].to_numpy(),
            "segmentation_method": cells["segmentation_method"].astype(str).to_numpy(),
            "gsm": np.full(counts.shape[0], gsm),
        },
        uns_units=SPATIAL_UNITS, platform=PLATFORM,
        source_url=_xenium_urls(gsm, title)["matrix"],
        uns_cohort={
            "name": COHORT,
            "gsm": gsm,
            "outcome": str(row["outcome"]),
            "n_gene_features": int(gene_mask.sum()),
        },
    )
    adata.obs.index = pd.Index(barcodes, name="cell_id")

    stats = adata_stats(adata)
    log_event({
        "event": "build_stats",
        "gsm": gsm,
        "patient_id": title,
        "n_obs": stats["n_obs"],
        "n_vars": stats["n_vars"],
        "counts_total": stats["counts_total"],
        "spatial_extent_um": stats["spatial_extent_um"],
        "logged_at": utc_now(),
    })
    print(f"[h5ad] {sid}: counts_total={stats['counts_total']:.0f} "
          f"extent_um={stats['spatial_extent_um']}")

    target = OUT_DIR / f"{sid}.h5ad"
    tmp = target.with_name(target.name + ".partial")
    try:
        adata.write_h5ad(tmp, compression="gzip")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
        del adata
        gc.collect()
    return target


def copy_legacy_h5ad(legacy: Path, target: Path) -> None:
    """Copy a v0.1.0 section without ever touching the source file."""
    tmp = target.with_name(target.name + ".copying")
    try:
        shutil.copy2(legacy, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def stage_processed(row: pd.Series, raw: dict) -> tuple[Path, dict, str]:
    """Produce the per-section h5ad (cached / copied from v0.1.0 / rebuilt)."""
    gsm, title = str(row["gsm"]), str(row["title"])
    target = OUT_DIR / f"{gsm}_{title}.h5ad"
    legacy = LEGACY_DIR / f"{gsm}_{title}.h5ad"

    if target.exists():
        try:
            summary = h5ad_summary(target)
            return target, summary, "cached"
        except Exception as exc:  # noqa: BLE001 - invalid cached output is replaced
            bad = target.with_name(target.name + f".invalid-{int(time.time())}")
            os.replace(target, bad)
            print(f"[h5ad][warn] cached {target.name} invalid ({exc}); moved to {bad.name}")

    if legacy.exists():
        try:
            legacy_summary = h5ad_summary(legacy)
            copy_legacy_h5ad(legacy, target)
            summary = h5ad_summary(target)
            n_expected = expected_cells_from_matrix(raw["matrix"])
            if summary["n_cells"] != n_expected:
                raise RuntimeError(
                    f"legacy cell count {summary['n_cells']} != raw matrix {n_expected}")
            return target, summary, "copied_from_v010"
        except Exception as exc:  # noqa: BLE001 - fall back to a clean rebuild
            print(f"[h5ad][warn] legacy {legacy.name} unusable ({exc}); rebuilding")
            target.unlink(missing_ok=True)

    assert_free_space(f"building {target.name}")
    path = build_h5ad(row, raw["matrix"], raw["cells"])
    summary = h5ad_summary(path)
    return path, summary, "rebuilt_from_raw"


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def write_json_strict(path: Path, payload: dict) -> None:
    """Atomic RFC-8259 JSON write with a strict re-parse check."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False, allow_nan=False, indent=2)
            fh.write("\n")
        with open(tmp, "r", encoding="utf-8") as fh:
            json.load(fh)  # strict re-parse
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def build_manifest(patients: list[dict], *, elapsed_s: float, peak_rss: int,
                   free_before: float, failures: list[dict],
                   status: str = "complete") -> dict:
    conditions = [p["condition"] for p in patients]
    n_pcr = int(sum(c == "pCR" for c in conditions))
    n_rd = int(sum(c == "RD" for c in conditions))
    total_cells = int(sum(p["n_cells"] for p in patients))

    common: list[str] = []
    if patients and len(patients) == N_PATIENTS:
        common = sorted(set.intersection(*[set(p.pop("_bio_genes")) for p in patients]))
    else:
        for p in patients:
            p.pop("_bio_genes", None)

    return {
        "schema_version": "2.0",
        "status": status,
        "cohort": COHORT,
        "title": ("Xenium 5K TNBC neoadjuvant-chemotherapy response cohort "
                  "(pathologic complete response vs residual disease)"),
        "platform": PLATFORM,
        "generated_at_utc": utc_now(),
        "samples_table": str(SAMPLES_TABLE),
        "raw_dir": str(RAW_DIR),
        "processed_dir": str(OUT_DIR),
        "n_patients": len(patients),
        "n_pcr": n_pcr,
        "n_rd": n_rd,
        "total_cells": total_cells,
        "common_bio_gene_count": len(common),
        "common_bio_genes": common,
        "spatial_units": SPATIAL_UNITS,
        "normalization": "log1p(CP10K) in X; raw integer counts in layers['counts']",
        "patients": patients,
        "failures": failures,
        "totals": {
            "raw_bytes": int(sum(r["bytes"] for p in patients for r in p["raw_files"])),
            "h5ad_bytes": int(sum(p["h5ad_bytes"] for p in patients)),
        },
        "disk": {
            "free_gb_before": round(free_before, 3),
            "free_gb_after": round(free_gb(), 3),
        },
        "wall_time_sec": round(elapsed_s, 3),
        "peak_rss_bytes": int(peak_rss),
        "peak_rss_gib": round(peak_rss / 1024**3, 4),
        "rss_budget_bytes": PEAK_RSS_LIMIT_BYTES,
    }


# ---------------------------------------------------------------------------
# main pipeline
# ---------------------------------------------------------------------------
def verify_outputs(meta: pd.DataFrame) -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"[verify] manifest: {MANIFEST_PATH} "
          f"({MANIFEST_PATH.stat().st_size} bytes)")
    print(f"[verify] patients={manifest['n_patients']} pCR={manifest['n_pcr']} "
          f"RD={manifest['n_rd']} total_cells={manifest['total_cells']} "
          f"common_bio_genes={manifest['common_bio_gene_count']}")
    if manifest["n_patients"] != N_PATIENTS:
        print(f"[verify][error] expected {N_PATIENTS} patients")
        return 1
    failures = []
    for row in meta.itertuples(index=False):
        path = OUT_DIR / f"{row.gsm}_{row.title}.h5ad"
        try:
            summary = h5ad_summary(path)
            if summary["patient_ids"] != [row.title]:
                raise RuntimeError(f"patient_id mismatch: {summary['patient_ids']}")
            if summary["conditions"] != [row.condition]:
                raise RuntimeError(f"condition mismatch: {summary['conditions']}")
            if summary["section_ids"] != [f"{row.gsm}_{row.title}"]:
                raise RuntimeError(f"section_id mismatch: {summary['section_ids']}")
        except Exception as exc:  # noqa: BLE001
            failures.append((row.gsm, str(exc)))
            print(f"[verify][fail] {row.gsm}: {exc}")
    if failures:
        print(f"[verify] {len(failures)} failed sections")
        return 1
    print(f"[verify] all {len(meta)} .h5ad files load cleanly; manifest parses strictly")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="only verify existing outputs (no download/build)")
    parser.add_argument("--only", default=None,
                        help="comma-separated GSMs to stage (debug runs; partial manifest)")
    args = parser.parse_args(argv)

    # build_section resolves normalize_log1p at call time; swap in the in-place
    # variant (identical values, lower peak RSS) for every rebuild.
    sac.normalize_log1p = _normalize_log1p_inplace

    meta = read_samples()
    if args.only:
        wanted = {g.strip() for g in args.only.split(",") if g.strip()}
        unknown = wanted - set(meta["gsm"])
        if unknown:
            raise SystemExit(f"unknown GSM(s): {sorted(unknown)}")
        meta = meta[meta["gsm"].isin(wanted)].reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify:
        return verify_outputs(meta)

    start = time.time()
    free_before = free_gb()
    peak_rss = 0
    patients: list[dict] = []
    failures: list[dict] = []
    sess = make_session()

    print(f"[{COHORT}] staging {len(meta)} patients "
          f"({int((meta.condition == 'pCR').sum())} pCR / "
          f"{int((meta.condition == 'RD').sum())} RD)")
    print(f"[{COHORT}] raw={RAW_DIR}")
    print(f"[{COHORT}] processed={OUT_DIR}")
    print(f"[{COHORT}] free_before={free_before:.2f} GB "
          f"(floor {MIN_FREE_GB:.0f} GB), RSS budget < 2 GiB")

    aborted: Optional[BaseException] = None
    try:
        for idx, row in meta.iterrows():
            gsm, title = str(row["gsm"]), str(row["title"])
            label = f"[{idx + 1}/{len(meta)}] {gsm} {title} [{row['condition']}]"
            t_patient = time.time()
            assert_free_space(f"patient {gsm}")
            try:
                raw, raw_records = stage_raw(row, sess)
                t_dl = time.time()
                target, summary, source = stage_processed(row, raw)
                t_build = time.time()

                if summary["patient_ids"] != [title]:
                    raise RuntimeError(f"patient_id {summary['patient_ids']} != {title}")
                if summary["conditions"] != [str(row["condition"])]:
                    raise RuntimeError(
                        f"condition {summary['conditions']} != {row['condition']}")
                if summary["section_ids"] != [f"{gsm}_{title}"]:
                    raise RuntimeError(
                        f"section_id {summary['section_ids']} != {gsm}_{title}")
                n_expected = expected_cells_from_matrix(raw["matrix"])
                if summary["n_cells"] != n_expected:
                    raise RuntimeError(
                        f"h5ad cells {summary['n_cells']} != raw matrix cells {n_expected}")

                entry = {
                    "gsm": gsm,
                    "patient_id": title,
                    "condition": str(row["condition"]),
                    "section_id": f"{gsm}_{title}",
                    "n_cells": int(summary["n_cells"]),
                    "n_genes_total": int(summary["n_genes_total"]),
                    "n_bio_genes": int(summary["n_bio_genes"]),
                    "spatial_extent_um": summary["spatial_extent_um"],
                    "raw_files": [
                        {k: r[k] for k in ("kind", "url", "path", "bytes", "mb",
                                           "sha256", "status")}
                        for r in raw_records
                    ],
                    "h5ad_path": str(target),
                    "h5ad_bytes": int(target.stat().st_size),
                    "h5ad_source": source,
                    "staged_at_utc": utc_now(),
                    "_bio_genes": summary["bio_genes"],
                }
                patients.append(entry)
                log_event({"event": "patient_staged", "gsm": gsm,
                           "patient_id": title, "condition": str(row["condition"]),
                           "n_cells": entry["n_cells"],
                           "n_genes_total": entry["n_genes_total"],
                           "n_bio_genes": entry["n_bio_genes"],
                           "h5ad_source": source,
                           "h5ad_bytes": entry["h5ad_bytes"],
                           "download_sec": round(t_dl - t_patient, 3),
                           "build_sec": round(t_build - t_dl, 3),
                           "logged_at": utc_now()})
                print(f"{label} {summary['n_cells']} cells x "
                      f"{summary['n_genes_total']} features "
                      f"(bio={summary['n_bio_genes']}) source={source} "
                      f"dl={t_dl - t_patient:.1f}s build={t_build - t_dl:.1f}s")
            except InsufficientSpace:
                raise
            except Exception as exc:  # noqa: BLE001 - record and continue
                failures.append({"gsm": gsm, "patient_id": title,
                                 "condition": str(row["condition"]),
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "failed_at_utc": utc_now()})
                print(f"{label} FAILED: {type(exc).__name__}: {exc}")
            finally:
                gc.collect()
                peak_rss = max(peak_rss, peak_rss_bytes())
                if peak_rss > PEAK_RSS_LIMIT_BYTES:
                    raise MemoryBudgetExceeded(
                        f"peak RSS {peak_rss / 1024**3:.3f} GiB exceeded 2 GiB budget")
    except (InsufficientSpace, MemoryBudgetExceeded) as exc:
        aborted = exc
        print(f"[{COHORT}][abort] {exc}")

    elapsed = time.time() - start
    peak_rss = max(peak_rss, peak_rss_bytes())
    complete = len(patients) == N_PATIENTS and not failures and aborted is None
    manifest = build_manifest(patients, elapsed_s=elapsed, peak_rss=peak_rss,
                              free_before=free_before, failures=failures,
                              status="complete" if complete else "incomplete")
    if complete:
        write_json_strict(MANIFEST_PATH, manifest)
        manifest_out = MANIFEST_PATH
    else:
        write_json_strict(PARTIAL_MANIFEST_PATH, manifest)
        manifest_out = PARTIAL_MANIFEST_PATH

    print("\n" + "=" * 72)
    print(f"[{COHORT}] status={manifest['status']} patients={manifest['n_patients']} "
          f"({manifest['n_pcr']} pCR / {manifest['n_rd']} RD)")
    print(f"[{COHORT}] total_cells={manifest['total_cells']} "
          f"common_bio_genes={manifest['common_bio_gene_count']}")
    print(f"[{COHORT}] wall_time={elapsed:.1f}s "
          f"peak_rss={peak_rss / 1024**3:.3f} GiB")
    print(f"[{COHORT}] raw_bytes={manifest['totals']['raw_bytes']} "
          f"h5ad_bytes={manifest['totals']['h5ad_bytes']} "
          f"free_after={manifest['disk']['free_gb_after']:.2f} GB")
    print(f"[{COHORT}] manifest={manifest_out}")
    if failures:
        print(f"[{COHORT}] failed GSMs: "
              f"{', '.join(f['gsm'] for f in failures)}")
    if aborted is not None:
        print(f"[{COHORT}] aborted: {aborted}")
        return 2
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
