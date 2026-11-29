#!/usr/bin/env python
"""Phase-3 comparator baselines for the two newly staged spatial cohorts.

Runs the *same* Python baseline suite implemented in
``scripts/python_baselines.py`` on

* ``GSE348499``  Xenium 5K TNBC, 6 pCR vs 6 RD (12 sections, 678,815 cells)
* ``STDS0000056`` Stereo-seq Axolotl regeneration, 3 x 2 DPI vs 3 x 15 DPI
  (6 sections, 52,909 cells, 26 author cell types)

Design constraints
------------------
* MEMORY: the 1.03 GB ``GSE348499_cohort.h5ad`` is never loaded.  The 12
  per-section files are streamed one at a time in two passes:

  pass 1  exact pseudobulk counts over **all** cells + HVG variance ranks
  pass 2  spatially stratified 5,000-cell subsample per slide (50 um tiles)
          carrying only the 300 HVGs.

  Peak RSS is sampled by a background thread and recorded in the summary.
* Pseudobulk mean DE uses **every** cell aggregated per patient, the full
  common biological gene universe, and no subsampling.
* Spatial baselines use the documented physical radii 75 / 200 / 500 um.
* ``STDS0000056`` Moran's I residualizes the author ``cell_type`` one-hot
  composition; the Xenium cohort has no staged cell-type labels, so its
  residualization is a recorded no-op.
* Outputs are confined to
  ``data/derived/baselines_GSE348499/``, ``data/derived/baselines_STDS0000056/``
  and ``results/phase3_baselines_summary.json``.

Examples
--------
    python scripts/run_phase3_baselines.py
    python scripts/run_phase3_baselines.py --cohorts GSE348499
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp

PROJECT_ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import python_baselines as pb  # noqa: E402  (tested baseline implementations)

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
DERIVED_DIR = DATA_DIR / "derived"
RESULTS_DIR = PROJECT_ROOT / "results"

CONTROL_RE = re.compile(r"^(NegControl|BLANK|Deprecated|Unassigned|Intergenic)",
                        re.IGNORECASE)

RADII_UM = [75.0, 200.0, 500.0]
TILE_UM = 50.0
MAX_HVG = 300
N_BINS = 6
K_DOMAINS = 5
PERMUTATIONS = 2000
SEED = 0

COHORT_SPECS: dict[str, dict] = {
    "GSE348499": {
        "platform": "Xenium (10x, 5K panel)",
        "case_label": "pCR",
        "subsample_cells": 5000,
        "tile_um": TILE_UM,
        "filter_control_probes": True,
        "composition_from_cell_type": False,
        "design_note": "6 pCR vs 6 RD patients, one section per patient",
    },
    "STDS0000056": {
        "platform": "Stereo-seq (BGI)",
        "case_label": "15DPI",
        "subsample_cells": None,  # all 52,909 cells fit comfortably in RAM
        "tile_um": None,
        "filter_control_probes": False,
        "composition_from_cell_type": True,
        "design_note": "Three sections per time point; animal-level independence is undocumented. Chip series differs by time point.",
    },
}


# --------------------------------------------------------------------------
# Runtime / memory instrumentation
# --------------------------------------------------------------------------
class PeakRSS:
    """Sample process RSS in the background and keep the maximum (MiB)."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.peak_bytes = 0
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.peak_bytes = max(self.peak_bytes, self._proc.memory_info().rss)
            except Exception:  # pragma: no cover - process teardown race
                break

    def start(self) -> "PeakRSS":
        self.peak_bytes = self._proc.memory_info().rss
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self.peak_bytes = max(self.peak_bytes, self._proc.memory_info().rss)
        except Exception:  # pragma: no cover
            pass
        return self.peak_bytes / (1024.0 ** 2)


# --------------------------------------------------------------------------
# Cohort file handling
# --------------------------------------------------------------------------
def section_files(cohort_dir: Path) -> list[Path]:
    """Per-section h5ad files, excluding the concatenated cohort object."""
    files = [f for f in sorted(cohort_dir.glob("*.h5ad"))
             if "cohort" not in f.stem.lower()]
    if not files:
        raise FileNotFoundError(f"No per-section .h5ad files under {cohort_dir}")
    return files


def build_gene_universe(files: Sequence[Path], *,
                        filter_controls: bool) -> tuple[list[str], dict]:
    """Intersect var_names using backed reads (no expression matrix loaded)."""
    per_section: list[list[str]] = []
    dropped = {}
    for f in files:
        A = ad.read_h5ad(f, backed="r")
        names = [str(g) for g in A.var_names]
        if filter_controls:
            kept = [g for g in names if not CONTROL_RE.match(g)]
            dropped[str(f.name)] = len(names) - len(kept)
        else:
            kept = names
            dropped[str(f.name)] = 0
        per_section.append(kept)
        A.file.close()
    common = set(per_section[0])
    for kept in per_section[1:]:
        common &= set(kept)
    # Preserve the first section's gene order for deterministic output.
    genes = [g for g in per_section[0] if g in common]
    meta = {
        "n_genes_per_section": [len(k) for k in per_section],
        "n_common_genes": len(genes),
        "control_probes_excluded_per_section": dropped if filter_controls else {},
        "control_probe_filter": (r"^(NegControl|BLANK|Deprecated|Unassigned|Intergenic)"
                                 if filter_controls else None),
    }
    return genes, meta


def _hvg_scores(A, gene_idx: np.ndarray, *, max_spots: int = 2000,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene variance and nonzero counts on a cell subsample (sparse-safe)."""
    X = A.X
    n = A.n_obs
    if n > max_spots:
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(n, max_spots, replace=False))
    else:
        rows = np.arange(n)
    Xs = X[rows]
    Xs = Xs[:, gene_idx]
    if not sp.issparse(Xs):
        Xs = sp.csr_matrix(Xs)
    Xs = Xs.tocsr().astype(np.float64)
    m = Xs.shape[0]
    sums = np.asarray(Xs.sum(axis=0)).ravel()
    sumsq = np.asarray(Xs.multiply(Xs).sum(axis=0)).ravel()
    var = (sumsq - sums ** 2 / max(m, 1)) / max(m - 1, 1)
    nz = np.asarray(Xs.getnnz(axis=0)).ravel()
    return var, nz


def pass1_pseudobulk_and_hvg(files: Sequence[Path], common_genes: Sequence[str],
                             *, max_spots: int = 2000,
                             seed: int = 0) -> dict:
    """Stream sections once: exact per-patient counts + HVG ranks + detection."""
    G = len(common_genes)
    acc: dict[str, np.ndarray] = {}
    cond: dict[str, str] = {}
    patients: list[str] = []
    rank_score = np.zeros(G, dtype=np.float64)
    detected = np.zeros(G, dtype=np.int64)  # cells with a nonzero count
    section_meta = []
    t0 = time.perf_counter()

    for f in files:
        A = ad.read_h5ad(f)
        pid = str(A.obs["patient_id"].iloc[0])
        sid = str(A.obs["section_id"].iloc[0])
        cond[pid] = str(A.obs["condition"].iloc[0])
        idx = pd.Index(A.var_names).get_indexer(list(common_genes))
        if (idx < 0).any():
            missing = [g for g, i in zip(common_genes, idx) if i < 0][:5]
            raise KeyError(f"{f.name}: common genes missing {missing}")
        C = A.layers["counts"] if "counts" in A.layers else A.X
        if not sp.issparse(C):
            C = sp.csr_matrix(C)
        C = C.tocsr()
        totals_all = np.asarray(C.sum(axis=0)).ravel()
        if pid not in acc:
            acc[pid] = np.zeros(G, dtype=np.float64)
            patients.append(pid)
        acc[pid] += totals_all[idx]
        detected += np.asarray(C.getnnz(axis=0)).ravel()[idx]

        var, nz = _hvg_scores(A, idx, max_spots=max_spots, seed=seed)
        order = np.argsort(np.argsort(var))
        rank_score += order / max(1, len(order) - 1)

        section_meta.append({
            "file": f.name,
            "section_id": sid,
            "patient_id": pid,
            "condition": str(A.obs["condition"].iloc[0]),
            "n_cells_total": int(A.n_obs),
            "n_genes_total": int(A.n_vars),
            "n_common_genes": int(G),
            "median_counts_per_cell": float(np.median(
                np.asarray(C.sum(axis=1)).ravel())),
        })
        del A, C, totals_all
        gc.collect()

    patients = sorted(acc)
    counts = np.vstack([acc[p] for p in patients])
    return {
        "counts": counts,
        "patients": patients,
        "conditions": cond,
        "rank_score": rank_score,
        "detected_cells": detected,
        "section_meta": section_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def pick_hvgs(common_genes: Sequence[str], rank_score: np.ndarray,
              detected: np.ndarray, *, max_genes: int = MAX_HVG,
              min_cells: int = 10) -> list[str]:
    candidates = np.flatnonzero(detected >= min_cells)
    if candidates.size == 0:
        candidates = np.arange(len(common_genes))
    top = candidates[np.argsort(rank_score[candidates])[::-1][:max_genes]]
    return [str(common_genes[i]) for i in top]


# --------------------------------------------------------------------------
# Spatial subsampling
# --------------------------------------------------------------------------
def stratified_tile_subsample(coords: np.ndarray, n_target: Optional[int], *,
                              tile_um: float = TILE_UM,
                              seed: int = 0) -> tuple[np.ndarray, dict]:
    """Round-robin sample across 50 um tiles so cells span the whole slide."""
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    if n_target is None or n <= n_target:
        n_tiles = None
        if tile_um:
            tiles = np.floor(coords / float(tile_um)).astype(np.int64)
            keys = tiles[:, 0] * 1_000_003 + tiles[:, 1]
            n_tiles = int(np.unique(keys).size)
        return np.arange(n), {
            "subsample_applied": False,
            "n_cells_total": int(n),
            "n_cells_sampled": int(n),
            "tile_um": tile_um,
            "n_tiles_occupied": n_tiles,
            "n_tiles_sampled": n_tiles,
        }

    tiles = np.floor(coords / float(tile_um)).astype(np.int64)
    keys = tiles[:, 0] * 1_000_003 + tiles[:, 1]
    _, codes = np.unique(keys, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    groups = np.split(order, boundaries)

    rng = np.random.default_rng(seed)
    groups = [rng.permutation(g) for g in groups]
    rng.shuffle(groups)

    picks: list[int] = []
    depth = 0
    n_groups = len(groups)
    while len(picks) < n_target and depth < max(len(g) for g in groups):
        for g in groups:
            if depth < len(g):
                picks.append(int(g[depth]))
                if len(picks) >= n_target:
                    break
        depth += 1
    picks_arr = np.sort(np.asarray(picks, dtype=np.int64))
    used = np.unique(codes[picks_arr]).size
    return picks_arr, {
        "subsample_applied": True,
        "n_cells_total": int(n),
        "n_cells_sampled": int(picks_arr.size),
        "tile_um": float(tile_um),
        "n_tiles_occupied": int(len(groups)),
        "n_tiles_sampled": int(used),
        "sampling": "round-robin across 50 um tiles after within-tile shuffle",
    }


def pass2_spatial(files: Sequence[Path], hvg_genes: Sequence[str], spec: dict,
                  seed: int = 0) -> tuple[list, dict, list[str]]:
    """Reload sections one at a time and keep only the HVGs (+ cell types)."""
    adatas = []
    meta = []
    composition_cols: set[str] = set()
    t0 = time.perf_counter()
    tile_um = spec.get("tile_um") or TILE_UM
    target = spec.get("subsample_cells")

    for f in files:
        A = ad.read_h5ad(f)
        coords = np.asarray(A.obsm["spatial"], dtype=np.float64)
        rows, sub_meta = stratified_tile_subsample(
            coords, target, tile_um=tile_um, seed=seed)
        idx_hvg = pd.Index(A.var_names).get_indexer(list(hvg_genes))
        if (idx_hvg < 0).any():
            raise KeyError(f"{f.name}: HVGs missing")
        C = A.layers["counts"] if "counts" in A.layers else A.X
        if not sp.issparse(C):
            C = sp.csr_matrix(C)
        Ch = C.tocsr()[rows][:, idx_hvg].tocsr()

        lib = np.asarray(Ch.sum(axis=1)).ravel().astype(np.float64)
        lib[lib <= 0] = 1.0
        X = np.log1p(Ch.toarray() / lib[:, None] * 1e4).astype(np.float32)

        obs = A.obs.iloc[rows][["patient_id", "section_id", "condition"]].copy()
        obs.index = [f"{A.obs_names[i]}" for i in rows]
        for c in ("patient_id", "section_id", "condition"):
            obs[c] = obs[c].astype(str)

        if spec.get("composition_from_cell_type") and "cell_type" in A.obs:
            ct = A.obs["cell_type"].astype(str).iloc[rows].to_numpy()
            dummies = pd.get_dummies(pd.Series(ct, index=obs.index),
                                     prefix="ct", dtype=float)
            for col in dummies.columns:
                obs[col] = dummies[col].to_numpy(dtype=np.float64)
                composition_cols.add(str(col))
            sub_meta["cell_type_counts"] = {
                str(k): int(v) for k, v in
                pd.Series(ct).value_counts().sort_index().items()}
            sub_meta["n_cell_types_present"] = int(pd.Series(ct).nunique())

        B = ad.AnnData(
            X=X,
            obs=obs,
            var=pd.DataFrame(index=list(hvg_genes)),
            obsm={"spatial": coords[rows].copy()},
            layers={"counts": Ch.astype(np.int32)},
        )
        B.uns["spatial_units"] = {"obsm_spatial_units": "micrometres"}
        adatas.append(B)
        sub_meta.update({
            "file": f.name,
            "section_id": str(A.obs["section_id"].iloc[0]),
            "patient_id": str(A.obs["patient_id"].iloc[0]),
            "condition": str(A.obs["condition"].iloc[0]),
            "n_genes_hvg": int(len(hvg_genes)),
            "n_cells_with_all_zero_counts": int((lib == 1.0).sum()),
        })
        meta.append(sub_meta)
        del A, C, Ch, X
        gc.collect()

    return adatas, {"sections": meta,
                    "n_sections": len(adatas),
                    "n_cells_spatial_used": int(sum(a.n_obs for a in adatas)),
                    "elapsed_sec": round(time.perf_counter() - t0, 2)}, \
        sorted(composition_cols)


# --------------------------------------------------------------------------
# Pseudobulk mean DE on pre-aggregated patient x gene counts
# --------------------------------------------------------------------------
def pseudobulk_from_counts(counts: np.ndarray, genes: Sequence[str],
                           patients: Sequence[str], conditions: dict,
                           *, detected: Optional[np.ndarray] = None,
                           case_label: Optional[str] = None,
                           min_total_counts: float = 10.0,
                           min_cells: int = 10) -> dict:
    """Same math as ``python_baselines.run_pseudobulk`` on a prebuilt matrix."""
    t0 = time.perf_counter()
    counts = np.asarray(counts, dtype=np.float64)
    keep = counts.sum(axis=0) >= min_total_counts
    if detected is not None:
        keep &= np.asarray(detected) >= min_cells
    g = [str(gene) for gene, k in zip(genes, keep) if k]
    counts = counts[:, keep]
    labels, case = pb.case_labels([conditions[p] for p in patients], case_label)
    logcpm = pb.log_cpm(counts)
    eb = pb.ebayes_moderated_t(logcpm, labels)
    lib = counts.sum(axis=1)
    glm = pb.nb_glm_wald(counts, labels, lib)
    table = pd.DataFrame({
        "gene": g,
        "logFC_pseudobulk": eb["effect"],
        "t_ebayes": eb["t"], "p_ebayes": eb["p"],
        "fdr_ebayes": pb.bh_fdr(eb["p"]),
        "t_ordinary": eb["t_ordinary"], "p_ordinary": eb["p_ordinary"],
        "prior_df": eb["prior_df"], "prior_s2": eb["prior_s2"],
        "logFC_nbglm": glm["logFC"], "dispersion": glm["dispersion"],
        "t_nbglm": glm["t"], "p_nbglm": glm["p"],
        "fdr_nbglm": pb.bh_fdr(glm["p"]),
        "total_counts": counts.sum(axis=0),
    }).sort_values("p_ebayes").reset_index(drop=True)
    summary = {
        "n_test": int(len(table)),
        "n_fdr05_ebayes": int((table["fdr_ebayes"] < 0.05).sum()),
        "n_fdr05_nbglm": int((table["fdr_nbglm"] < 0.05).sum()),
        "prior_df": eb["prior_df"], "prior_s2": eb["prior_s2"],
        "patients": list(patients), "case_label": case,
        "min_total_counts": float(min_total_counts),
        "min_cells_detected": int(min_cells),
        "genes_dropped_low_expression": int(len(genes) - len(g)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return {"table": table, "summary": summary,
            "pseudobulk_counts": pd.DataFrame(
                counts, index=list(patients), columns=g)}


def run_naive_all_spots(adatas: list, genes: list[str], radii: list[float],
                        *, seed: int = 0,
                        case_label: Optional[str] = None) -> dict:
    """``python_baselines.run_naive`` but using every supplied spot."""
    t0 = time.perf_counter()
    tab = pb.naive_spot_wilcoxon(adatas, genes, max_spots=10 ** 9,
                                 seed=seed, case_label=case_label)
    sec = pb.naive_section_moran(adatas, genes, radii, case_label=case_label)
    cal = pb.null_calibration_demo(seed=seed)
    out = tab.merge(sec, on="gene", how="left")
    return {"table": out, "calibration": cal,
            "summary": {
                "n_test": int(len(out)),
                "n_genes_spot_wilcoxon": int(len(tab)),
                "n_fdr05_spot": int((tab["fdr_spot_wilcoxon"] < 0.05).sum()),
                "n_fdr05_section_moran":
                    int((out["fdr_section"] < 0.05).sum()),
                "spot_test": "pooled spot-level Mann-Whitney U on log-normalized HVG expression",
                "n_spots_used": int(out["n_case_spots"].iloc[0]
                                    + out["n_control_spots"].iloc[0])
                if len(out) else 0,
                "elapsed_sec": round(time.perf_counter() - t0, 2)}}


# --------------------------------------------------------------------------
# One cohort end-to-end
# --------------------------------------------------------------------------
def run_cohort(cohort: str, *, write: bool = True) -> dict:
    spec = COHORT_SPECS[cohort]
    cdir = PROCESSED_DIR / cohort
    files = section_files(cdir)
    outdir = DERIVED_DIR / f"baselines_{cohort}"
    monitor = PeakRSS().start()
    t_cohort = time.perf_counter()

    print(f"\n=== {cohort} ({spec['platform']}) : {len(files)} sections ===",
          flush=True)
    common_genes, gene_meta = build_gene_universe(
        files, filter_controls=spec["filter_control_probes"])
    print(f"[genes] common={len(common_genes)} "
          f"per-section={gene_meta['n_genes_per_section']}", flush=True)

    p1 = pass1_pseudobulk_and_hvg(files, common_genes, seed=SEED)
    print(f"[pass1] {p1['elapsed_sec']}s  patients={len(p1['patients'])} "
          f"conditions={pd.Series(p1['conditions']).value_counts().to_dict()}",
          flush=True)

    hvg = pick_hvgs(common_genes, p1["rank_score"], p1["detected_cells"],
                    max_genes=MAX_HVG)
    print(f"[hvg] n={len(hvg)} first10={hvg[:10]}", flush=True)

    spatial_adatas, spatial_meta, composition_cols = pass2_spatial(
        files, hvg, spec, seed=SEED)
    print(f"[pass2] {spatial_meta['elapsed_sec']}s cells="
          f"{spatial_meta['n_cells_spatial_used']} "
          f"composition_cols={len(composition_cols)}", flush=True)

    results: dict = {}
    module_times: dict[str, float] = {}

    t = time.perf_counter()
    results["pseudobulk"] = pseudobulk_from_counts(
        p1["counts"], common_genes, p1["patients"], p1["conditions"],
        detected=p1["detected_cells"], case_label=spec["case_label"])
    module_times["pseudobulk"] = round(time.perf_counter() - t, 2)
    print(f"[pseudobulk] {module_times['pseudobulk']}s genes="
          f"{results['pseudobulk']['summary']['n_test']} "
          f"eBayes-FDR<0.05="
          f"{results['pseudobulk']['summary']['n_fdr05_ebayes']} "
          f"NB-GLM-FDR<0.05="
          f"{results['pseudobulk']['summary']['n_fdr05_nbglm']}", flush=True)
    del p1["counts"]

    t = time.perf_counter()
    results["moran"] = pb.run_moran(
        spatial_adatas, hvg, RADII_UM,
        composition_cols=composition_cols or None,
        residualize=True, permutations=PERMUTATIONS, seed=SEED,
        case_label=spec["case_label"])
    module_times["moran"] = round(time.perf_counter() - t, 2)
    print(f"[moran] {module_times['moran']}s perm-FDR<0.05="
          f"{results['moran']['summary']['n_fdr05']} patient-t-FDR<0.05="
          f"{results['moran']['summary']['n_fdr05_patient_parametric']}",
          flush=True)

    t = time.perf_counter()
    results["variogram"] = pb.run_variogram(
        spatial_adatas, hvg, max_lag_um=500.0, n_bins=N_BINS,
        permutations=PERMUTATIONS, seed=SEED,
        case_label=spec["case_label"])
    module_times["variogram"] = round(time.perf_counter() - t, 2)
    print(f"[variogram] {module_times['variogram']}s perm-FDR<0.05="
          f"{results['variogram']['summary']['n_fdr05']} patient-t-FDR<0.05="
          f"{results['variogram']['summary']['n_fdr05_patient_parametric']}",
          flush=True)

    t = time.perf_counter()
    results["naive"] = run_naive_all_spots(
        spatial_adatas, hvg, RADII_UM, seed=SEED,
        case_label=spec["case_label"])
    results["naive"]["summary"]["calibration"] = results["naive"]["calibration"]
    module_times["naive"] = round(time.perf_counter() - t, 2)
    print(f"[naive] {module_times['naive']}s spot-FDR<0.05="
          f"{results['naive']['summary']['n_fdr05_spot']} "
          f"section-Moran-FDR<0.05="
          f"{results['naive']['summary']['n_fdr05_section_moran']}", flush=True)

    t = time.perf_counter()
    results["domain"] = pb.run_domain(
        spatial_adatas, hvg, k=K_DOMAINS, seed=SEED,
        case_label=spec["case_label"])
    module_times["domain"] = round(time.perf_counter() - t, 2)
    print(f"[domain] {module_times['domain']}s interaction-FDR<0.05="
          f"{results['domain']['summary']['n_fdr05']}", flush=True)

    total_sec = round(time.perf_counter() - t_cohort, 2)
    peak_mb = monitor.stop()

    design = pb.describe_cohort(spatial_adatas)
    n_cells_total = int(sum(m["n_cells_total"] for m in p1["section_meta"]))
    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort": cohort,
        "platform": spec["platform"],
        "design_note": spec["design_note"],
        "design": design,
        "n_cells_total": n_cells_total,
        "n_cells_spatial_used": spatial_meta["n_cells_spatial_used"],
        "genes_tested": int(len(hvg)),
        "hvg_genes": list(hvg),
        "radii_um": RADII_UM,
        "variogram_max_lag_um": 500.0,
        "variogram_n_bins": N_BINS,
        "tile_um": spec.get("tile_um"),
        "k_domains": K_DOMAINS,
        "permutations": PERMUTATIONS,
        "case_label": spec["case_label"],
        "gene_universe": {
            "n_common": len(common_genes),
            "per_section": gene_meta["n_genes_per_section"],
            "control_probes_excluded_per_section":
                gene_meta["control_probes_excluded_per_section"],
            "control_probe_filter": gene_meta["control_probe_filter"],
            "pseudobulk_tested": results["pseudobulk"]["summary"]["n_test"],
            "pseudobulk_filter": {
                "min_total_counts": results["pseudobulk"]["summary"]
                ["min_total_counts"],
                "min_cells_detected": results["pseudobulk"]["summary"]
                ["min_cells_detected"],
                "genes_dropped_low_expression":
                    results["pseudobulk"]["summary"]
                    ["genes_dropped_low_expression"],
            },
        },
        "spatial_subsample": spatial_meta,
        "composition_residualization": {
            "requested": bool(spec["composition_from_cell_type"]),
            "n_columns": len(composition_cols),
            "columns": composition_cols,
            "source": ("author obs['cell_type'] one-hot (ct_*)"
                       if composition_cols else
                       "no cell_type labels staged; residualization is a no-op"),
        },
        "section_streaming_meta": p1["section_meta"],
        "modules": {name: results[name]["summary"] for name in results},
        "module_runtimes_sec": module_times,
        "pass_runtimes_sec": {
            "pass1_pseudobulk_hvg": p1["elapsed_sec"],
            "pass2_spatial_subsample": spatial_meta["elapsed_sec"],
        },
        "runtime_sec_total": total_sec,
        "peak_rss_mb": round(peak_mb, 1),
        "units": "obsm['spatial'] in micrometres",
        "interpreter": sys.version.split()[0],
        "implementation": "scripts/python_baselines.py math, streamed by "
                          "scripts/run_phase3_baselines.py",
    }
    summary.setdefault("outputs", {})

    if write:
        written = pb.write_outputs(outdir, results, summary)
        print(f"[done] {written and len(written)} outputs -> {outdir}", flush=True)
    return summary


# --------------------------------------------------------------------------
# Unified 4-cohort summary
# --------------------------------------------------------------------------
PLATFORMS = {
    "GSE220442": "Visium (10x, 55 um)",
    "GSE346380": "CosMx SMI (NanoString)",
    "GSE348499": "Xenium (10x, 5K panel)",
    "STDS0000056": "Stereo-seq (BGI)",
}


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _top_pseudobulk(outdir: Path, n: int = 15) -> list[dict]:
    f = outdir / "pseudobulk_table.csv.gz"
    if not f.exists():
        return []
    tab = pd.read_csv(f)
    if "p_ebayes" not in tab:
        return []
    tab = tab.sort_values("p_ebayes").head(n)
    rows = []
    for _, r in tab.iterrows():
        rows.append({
            "gene": str(r["gene"]),
            "logFC": float(r.get("logFC_pseudobulk", np.nan)),
            "t_ebayes": float(r.get("t_ebayes", np.nan)),
            "p_ebayes": float(r.get("p_ebayes", np.nan)),
            "fdr_ebayes": float(r.get("fdr_ebayes", np.nan)),
            "direction": "up_in_case" if r.get("logFC_pseudobulk", 0) >= 0
                         else "down_in_case",
        })
    return rows


def _module_view(mod: dict) -> dict:
    keys = ("n_test", "n_genes_spot_wilcoxon", "n_fdr05",
            "n_fdr05_patient_parametric", "permutation_p_floor",
            "n_fdr05_ebayes", "n_fdr05_nbglm", "n_fdr05_spot",
            "n_fdr05_section_moran", "elapsed_sec", "k_domains",
            "n_patients_used", "dropped_patients", "max_lag_um", "n_bins",
            "radii_um", "permutation", "case_label",
            "composition_residualized", "n_spots_used")
    out = {k: mod[k] for k in keys if k in mod}
    if "elapsed_sec" in out:
        out["runtime_sec"] = out["elapsed_sec"]
    return out


def _calibration(summary: dict, outdir: Path) -> Optional[dict]:
    cal = (summary.get("modules", {}).get("naive", {}) or {}).get("calibration")
    if cal is None:
        cal = _load_json(outdir / "naive_calibration.json")
    return cal


def build_unified_summary() -> dict:
    cohorts: dict[str, dict] = {}
    rows: list[dict] = []

    for cohort in ("GSE220442", "GSE346380", "GSE348499", "STDS0000056"):
        outdir = DERIVED_DIR / f"baselines_{cohort}"
        summary = _load_json(outdir / "summary.json")
        if summary is None:
            continue
        design = summary.get("design", {})
        n_cells = summary.get("n_cells_total")
        if n_cells is None:
            n_cells = int(sum(s.get("n_spots", 0)
                              for s in design.get("sections", [])))
        n_cells_spatial = summary.get("n_cells_spatial_used")
        if n_cells_spatial is None:
            n_cells_spatial = int(sum(s.get("n_spots", 0)
                                      for s in design.get("sections", [])))
        entry = {
            "platform": PLATFORMS.get(cohort, summary.get("platform")),
            "case_label": summary.get("case_label"),
            "design": {
                "n_sections": design.get("n_sections"),
                "n_patients": design.get("n_patients"),
                "condition_counts": design.get("condition_counts"),
                "n_cells_total": int(n_cells) if n_cells is not None else None,
            },
            "spatial_genefilter": {
                "genes_tested": summary.get("genes_tested"),
                "radii_um": summary.get("radii_um"),
                "tile_um": summary.get("tile_um"),
                "n_cells_spatial_used": n_cells_spatial,
            },
            "pseudobulk": _module_view(
                (summary.get("modules", {}) or {}).get("pseudobulk", {})),
            "modules": {name: _module_view(mod)
                        for name, mod in
                        (summary.get("modules", {}) or {}).items()},
            "naive_calibration": _calibration(summary, outdir),
            "top_pseudobulk_genes": _top_pseudobulk(outdir),
            "runtime_sec_total": summary.get("runtime_sec_total",
                                             summary.get("elapsed_sec")),
            "peak_rss_mb": summary.get("peak_rss_mb"),
            "output_dir": str(outdir),
            "source": str(outdir / "summary.json"),
        }
        cohorts[cohort] = entry

        mods = entry["modules"]
        cal = entry["naive_calibration"] or {}
        rows.append({
            "cohort": cohort,
            "platform": entry["platform"],
            "n_patients": entry["design"]["n_patients"],
            "conditions": entry["design"]["condition_counts"],
            "n_cells_total": entry["design"]["n_cells_total"],
            "n_cells_spatial_used":
                entry["spatial_genefilter"]["n_cells_spatial_used"],
            "genes_spatial": entry["spatial_genefilter"]["genes_tested"],
            "radii_um": entry["spatial_genefilter"]["radii_um"],
            "pseudobulk_genes_tested": entry["pseudobulk"].get("n_test"),
            "moran_fdr05": mods.get("moran", {}).get("n_fdr05"),
            "moran_patient_t_fdr05":
                mods.get("moran", {}).get("n_fdr05_patient_parametric"),
            "variogram_fdr05": mods.get("variogram", {}).get("n_fdr05"),
            "variogram_patient_t_fdr05":
                mods.get("variogram", {}).get("n_fdr05_patient_parametric"),
            "pseudobulk_ebayes_fdr05":
                entry["pseudobulk"].get("n_fdr05_ebayes"),
            "pseudobulk_nbglm_fdr05":
                entry["pseudobulk"].get("n_fdr05_nbglm"),
            "domain_fdr05": mods.get("domain", {}).get("n_fdr05"),
            "naive_spot_fdr05": mods.get("naive", {}).get("n_fdr05_spot"),
            "naive_spot_n_genes": mods.get("naive", {}).get("n_genes_spot_wilcoxon"),
            "naive_section_moran_fdr05":
                mods.get("naive", {}).get("n_fdr05_section_moran"),
            "naive_fpr": cal.get("naive_fpr"),
            "patient_fpr": cal.get("patient_fpr"),
            "runtime_sec": entry["runtime_sec_total"],
            "peak_rss_mb": entry["peak_rss_mb"],
        })

    physwave = {}
    pw_path = RESULTS_DIR / "ad_gse220442_summary.json"
    pw = _load_json(pw_path)
    if pw:
        physwave["GSE220442"] = {
            "source": str(pw_path),
            "genes": pw.get("genes", {}).get("n_genes"),
            "band_stats": pw.get("genes", {}).get("band_stats"),
            "eb_top_30_first5": pw.get("genes", {}).get("eb_top_30", [])[:5],
        }
    for cohort in ("GSE346380", "GSE348499", "STDS0000056"):
        hit = sorted(RESULTS_DIR.glob(f"*{cohort.lower()}*")) + sorted(RESULTS_DIR.glob(f"*{cohort}*"))
        hit = sorted(set(hit))
        physwave[cohort] = {
            "available": bool(hit),
            "files": [str(p) for p in hit],
            "note": (f"Phase-3 PhysWave {cohort} results present in results/." if hit
                     else "no PhysWave result file in results/ yet; produced by the "
                          "separate PhysWave phase-3 workstream"),
        }

    note = (
        "Configurations are recorded exactly as run. GSE220442/GSE346380 "
        "baselines predate this phase and used 150/300 spatial HVGs with "
        "default radius ladders; GSE348499/STDS0000056 use 300 HVGs and the "
        "fixed physical radii 75/200/500 um, so discovery counts are "
        "directly comparable within a cohort and only approximately across "
        "cohorts of different platforms/panel sizes."
    )
    perm_note = (
        "For balanced two-sided designs with complement symmetry, exact randomization "
        "p-value floors are 2/20 = 0.10 (3v3) and 2/924 = 0.002165 (6v6), as implemented "
        "in PhysWave. The Python baseline helper retains add-one smoothing (b+1)/(M+1) "
        "after exhaustive enumeration, yielding floors 3/21 = 0.142857 (3v3) and "
        "3/925 = 0.003243 (6v6). Moran BH adjustment is applied per radius across genes. "
        "Naive spot Wilcoxon counts are deduplicated per gene."
    )
    domain_note = (
        "The domain-interaction proxy runs KMeans on each section's spatial "
        "coordinates independently, so domain indices are not aligned across "
        "patients. Its F-test therefore captures condition x spatial-domain "
        "profile shape but can also pick up arbitrary label geometry "
        "differences between slides; treat domain hits as a screening proxy, "
        "not a calibrated spatial-domain test."
    )
    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schema": "phase3_baselines_v1",
        "suite": "python_baselines (Moran, variogram, pseudobulk eBayes/NB-GLM, "
                 "naive spot Wilcoxon, KMeans domain interaction)",
        "cohort_order": ["GSE220442", "GSE346380", "GSE348499",
                         "STDS0000056"],
        "cohorts": cohorts,
        "platform_table": rows,
        "physwave_reference": physwave,
        "config_note": note,
        "permutation_resolution_note": perm_note,
        "domain_proxy_note": domain_note,
        "naive_calibration_note": (
            "null_calibration_demo simulates a strict null with patient-level "
            "shifts (6 patients, 2 sections each, tau=1.2). The pooled naive "
            "spot Wilcoxon treats patient shifts as independent spot evidence, "
            "so its FPR is far above alpha; the patient-level pseudobulk test "
            "is calibrated near alpha."),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohorts", nargs="*", default=list(COHORT_SPECS),
                    choices=list(COHORT_SPECS))
    ap.add_argument("--no-write", action="store_true",
                    help="run everything but do not write outputs")
    args = ap.parse_args(argv)

    monitor = PeakRSS().start()
    summaries = {}
    for cohort in args.cohorts:
        summaries[cohort] = run_cohort(cohort, write=not args.no_write)

    if not args.no_write:
        unified = build_unified_summary()
        unified["driver_peak_rss_mb"] = round(monitor.stop(), 1)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "phase3_baselines_summary.json"
        out.write_text(json.dumps(unified, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"\n[unified] -> {out}", flush=True)
        print(json.dumps(unified["platform_table"], indent=2,
                         ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
