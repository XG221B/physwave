#!/usr/bin/env python
"""CPU-friendly Python comparator baselines for PhysWave cohorts.

All baselines consume the same multi-sample cohort contract:

* ``list[anndata.AnnData]`` — one section per element (or one concatenated
  AnnData split by ``obs['section_id']``)
* ``obs['patient_id']``, ``obs['section_id']``, ``obs['condition']``
* ``obsm['spatial']`` in micrometres
* ``layers['counts']`` raw integer counts

Implemented baselines
---------------------
1. ``moran``      Patient-level multi-radius Moran's I, optional composition
                  residualization, patient-level Welch t + exact/Monte-Carlo
                  patient-label permutation.
2. ``variogram``  Patient-level multi-distance spatial variogram (binned
                  semivariance), patient-level inference per lag + slope.
3. ``pseudobulk`` Patient-level log-CPM pseudobulk, limma-style Empirical Bayes
                  moderated t, plus a vectorized NB/quasi-Poisson GLM control.
4. ``naive``      Deliberately pseudo-replicated spot-level Wilcoxon and
                  section-level Moran t-test, with a null simulation quantifying
                  Type-I inflation.
5. ``domain``     Spatial KMeans domains + condition x domain pseudobulk
                  interaction F-test (Python DESpace-like baseline).

Outputs go under ``data/derived/`` (never ``results/`` except the manifest).

Examples
--------
    python scripts/python_baselines.py --self-test
    python scripts/python_baselines.py --cohort data/processed/GSE220442 \
        --out data/derived/baselines_GSE220442 --max-genes 300 --permutations 1000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.special import digamma as _digamma, polygamma as _polygamma
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
DERIVED_DIR = PROJECT_ROOT / "data" / "derived"


# --------------------------------------------------------------------------
# Cohort loading / gene selection
# --------------------------------------------------------------------------
def load_cohort(path: Path | str) -> tuple[list, dict]:
    """Load a cohort directory or .h5ad file into per-section AnnData objects."""
    import anndata as ad

    p = Path(path)
    if p.is_file():
        adata = ad.read_h5ad(p)
    else:
        combined = sorted(p.glob("*_cohort.h5ad"))
        if combined:
            adata = ad.read_h5ad(combined[0])
        else:
            files = sorted(p.glob("*.h5ad"))
            if not files:
                raise FileNotFoundError(f"No .h5ad files under {p}")
            # Prefer individual sections, but a multi-section file is fine.
            adata = ad.read_h5ad(files[0])
            if adata.obs.get("section_id", pd.Series(dtype=str)).nunique() <= 1:
                adatas = [ad.read_h5ad(f) for f in files]
                return adatas, describe_cohort(adatas)

    if "section_id" not in adata.obs:
        adata.obs["section_id"] = "section0"
    sections = []
    for sid, sub in adata.obs.groupby("section_id", observed=True):
        sections.append(adata[sub.index].copy())
    return sections, describe_cohort(sections)


def describe_cohort(adatas: list) -> dict:
    patients = {}
    sections = []
    for a in adatas:
        sid = str(a.obs["section_id"].iloc[0])
        pid = str(a.obs["patient_id"].iloc[0])
        cond = str(a.obs["condition"].iloc[0])
        patients[pid] = cond
        sections.append({"section_id": sid, "patient_id": pid,
                         "condition": cond, "n_spots": int(a.n_obs),
                         "n_genes": int(a.n_vars)})
    cond_counts = pd.Series(list(patients.values())).value_counts().to_dict()
    return {"n_sections": len(adatas),
            "n_patients": len(patients),
            "patients": patients,
            "condition_counts": {str(k): int(v) for k, v in cond_counts.items()},
            "sections": sections}


def _dense_X(ad, genes: Sequence[str], layer: str = "X") -> np.ndarray:
    idx = pd.Index(ad.var_names).get_indexer(list(genes))
    if (idx < 0).any():
        missing = [g for g, i in zip(genes, idx) if i < 0][:5]
        raise KeyError(f"Genes missing from section: {missing}")
    if layer == "X":
        X = ad.X
    else:
        X = ad.layers[layer]
    X = X[:, idx]
    return np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float64)


def _counts(ad, genes: Sequence[str]) -> sp.csr_matrix:
    idx = pd.Index(ad.var_names).get_indexer(list(genes))
    if "counts" in ad.layers:
        C = ad.layers["counts"][:, idx]
    else:  # assume X holds counts
        C = ad.X[:, idx]
    if not sp.issparse(C):
        C = sp.csr_matrix(C)
    return C.tocsr()


def common_genes(adatas: list) -> list[str]:
    common = set(adatas[0].var_names)
    for a in adatas[1:]:
        common &= set(a.var_names)
    return [g for g in adatas[0].var_names if g in common]


def _sparse_gene_stats(ad, genes: Sequence[str], max_spots: int = 2000,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene variance of X and nonzero spot counts without densifying."""
    idx = pd.Index(ad.var_names).get_indexer(list(genes))
    X = ad.X[:, idx]
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr().astype(np.float64)
    if X.shape[0] > max_spots:
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(X.shape[0], max_spots, replace=False))
        X = X[rows]
    n = X.shape[0]
    sums = np.asarray(X.sum(axis=0)).ravel()
    sumsq = np.asarray(X.multiply(X).sum(axis=0)).ravel()
    var = (sumsq - sums ** 2 / max(n, 1)) / max(n - 1, 1)
    nz = np.asarray(X.getnnz(axis=0)).ravel()
    return var, nz


def select_genes(adatas: list, max_genes: int = 300,
                 genes: Optional[Sequence[str]] = None,
                 min_cells: int = 10) -> list[str]:
    """Highly variable genes on the shared gene universe (sparse, CPU-cheap)."""
    common = common_genes(adatas)
    if genes is not None:
        wanted = [g for g in genes if g in common]
        return wanted
    if len(common) <= max_genes:
        return common

    # Average per-section rank-standardized variance on a spot subsample.
    var_scores = np.zeros(len(common), dtype=np.float64)
    expr = np.zeros(len(common), dtype=np.int64)
    for a in adatas:
        v, nz = _sparse_gene_stats(a, common, seed=0)
        order = np.argsort(np.argsort(v))
        var_scores += order / max(1, len(order) - 1)
        expr += nz
    ok = expr >= min_cells
    candidates = np.where(ok)[0]
    top = candidates[np.argsort(var_scores[candidates])[::-1][:max_genes]]
    return [common[i] for i in top]


# --------------------------------------------------------------------------
# Spatial graphs
# --------------------------------------------------------------------------
def median_neighbor_distance(ad, coords_key: str = "spatial") -> float:
    coords = np.asarray(ad.obsm[coords_key], dtype=np.float64)
    if coords.shape[0] < 2:
        return float("nan")
    tree = cKDTree(coords)
    d, _ = tree.query(coords, k=2)
    return float(np.median(d[:, 1]))


def default_radii(adatas: list, coords_key: str = "spatial") -> list[float]:
    nn = float(np.nanmedian([median_neighbor_distance(a, coords_key)
                             for a in adatas]))
    if not np.isfinite(nn) or nn <= 0:
        nn = 100.0
    # Multi-scale ladder around the sampling pitch: ~1.5x, 3x, 6x NN distance.
    return [round(nn * f, 3) for f in (1.5, 3.0, 6.0)]


def build_spatial_graph(coords: np.ndarray, radius_um: float,
                        *, row_normalize: bool = True,
                        knn_fallback: int = 6) -> sp.csr_matrix:
    """Binary radius graph (symmetric), plus kNN edges for isolated spots."""
    coords = np.asarray(coords, dtype=np.float64)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(radius_um, output_type="ndarray")
    n = coords.shape[0]
    if pairs.size == 0:
        pairs = np.empty((0, 2), dtype=np.int64)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]]) if len(pairs) else np.array([], int)
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]]) if len(pairs) else np.array([], int)
    W = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                      shape=(n, n))
    W.setdiag(0)
    W.eliminate_zeros()
    # Isolated spots: connect to nearest k neighbours so Moran's I is defined.
    deg = np.asarray(W.sum(axis=1)).ravel()
    isolated = np.where(deg == 0)[0]
    if isolated.size and n > 1:
        k = min(knn_fallback + 1, n)
        d, nn = tree.query(coords[isolated], k=k)
        rr, cc = [], []
        for row_i, (dist_row, idx_row) in enumerate(zip(d, nn)):
            for dist, j in zip(dist_row[1:], idx_row[1:]):
                rr.extend([isolated[row_i], int(j)])
                cc.extend([int(j), isolated[row_i]])
        extra = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, n))
        W = W + extra
        W.setdiag(0)
        W.eliminate_zeros()
    if row_normalize:
        deg = np.asarray(W.sum(axis=1)).ravel()
        inv = np.zeros_like(deg)
        ok = deg > 0
        inv[ok] = 1.0 / deg[ok]
        W = sp.diags(inv) @ W
    return W.tocsr()


def composition_columns(ad, explicit: Optional[Sequence[str]] = None) -> list[str]:
    if explicit:
        return [c for c in explicit if c in ad.obs]
    prefixes = ("ct_", "celltype_", "cell_type_", "composition_", "prop_")
    return [c for c in ad.obs.columns
            if any(str(c).lower().startswith(p) for p in prefixes)]


def residualize_composition(Y: np.ndarray, C: np.ndarray) -> np.ndarray:
    C = np.nan_to_num(np.asarray(C, dtype=np.float64), nan=0.0,
                      posinf=0.0, neginf=0.0)
    # Drop all-zero / zero-variance composition columns (absent categories).
    if C.size:
        C = C[:, C.std(axis=0) > 0]
    if C.size == 0:
        return Y
    C1 = np.column_stack([np.ones(C.shape[0]), C])
    beta, *_ = np.linalg.lstsq(C1, Y, rcond=None)
    return Y - C1 @ beta


# --------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------
def welch_t(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Welch t and two-sided p for rows/columns ``X`` (patients x genes)."""
    m = labels.astype(bool)
    n1, n2 = int(m.sum()), int((~m).sum())
    if n1 < 2 or n2 < 2:
        nan = np.full(X.shape[1], np.nan)
        return nan, nan.copy()
    x1, x2 = X[m], X[~m]
    m1, m2 = x1.mean(axis=0), x2.mean(axis=0)
    v1, v2 = x1.var(axis=0, ddof=1), x2.var(axis=0, ddof=1)
    se2 = v1 / n1 + v2 / n2
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (m1 - m2) / np.sqrt(se2)
    df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    p = 2 * stats.t.sf(np.abs(t), df)
    t[~np.isfinite(t)] = np.nan
    p[~np.isfinite(p)] = np.nan
    return t, p


CONTROL_LABELS = {"control", "ctrl", "normal", "normal_lung", "ct", "wt",
                  "healthy", "rd"}


def infer_case_label(conditions, case_label: Optional[str] = None) -> str:
    """Choose the case label when the user has not supplied one."""
    if case_label is not None:
        return str(case_label)
    uniq = sorted({str(c) for c in conditions})
    if not uniq:
        return "case"
    non_control = [c for c in uniq if c.lower() not in CONTROL_LABELS]
    if len(non_control) == 1:
        return non_control[0]
    if non_control:
        return non_control[-1]
    return uniq[-1]


def case_labels(conditions, case_label: Optional[str] = None):
    label = infer_case_label(conditions, case_label)
    return np.array([str(c) == label for c in conditions]), label


def _nanmean(a, axis=0):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(pv)
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty_like(pv)
    tmp[order] = q
    out[ok] = tmp
    return out


def patient_permutation_p(patient_matrix: np.ndarray, labels: np.ndarray,
                          *, permutations: int = 2000, seed: int = 0,
                          max_exact: int = 5000) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two-sided patient-label permutation p-values (exact when feasible)."""
    X = np.asarray(patient_matrix, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    P = X.shape[0]
    n1 = int(labels.sum())
    t_obs, _ = welch_t(X, labels)

    n_comb = math.comb(P, n1)
    exact = n_comb <= max_exact
    if exact:
        assignments = list(combinations(range(P), n1))
    else:
        rng = np.random.default_rng(seed)
        assignments = [tuple(rng.choice(P, n1, replace=False))
                       for _ in range(permutations)]

    ge = np.zeros(X.shape[1], dtype=np.int64)
    valid = np.zeros(X.shape[1], dtype=np.int64)
    for combo in assignments:
        mask = np.zeros(P, dtype=bool)
        mask[list(combo)] = True
        t_perm, _ = welch_t(X, mask)
        good = np.isfinite(t_perm) & np.isfinite(t_obs)
        ge[good] += (np.abs(t_perm[good]) >= np.abs(t_obs[good]) - 1e-12)
        valid[good] += 1
    p = np.where(valid > 0, (ge + 1) / (valid + 1), np.nan)
    return t_obs, p, {"mode": "exact" if exact else "monte_carlo",
                      "n_assignments": len(assignments),
                      "n_combinations": int(n_comb)}


def _patient_matrix(rows: pd.DataFrame, value_col: str, patients: list[str],
                    genes: list[str]) -> np.ndarray:
    mat = rows.pivot_table(index="patient_id", columns="gene",
                           values=value_col, aggfunc="mean")
    return mat.reindex(index=patients, columns=genes).to_numpy(dtype=np.float64)


# --------------------------------------------------------------------------
# 1. Patient-level multi-radius Moran's I
# --------------------------------------------------------------------------
def moran_i_multi(W: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
    Yc = Y - Y.mean(axis=0, keepdims=True)
    WY = W @ Yc
    num = np.einsum("ij,ij->j", Yc, WY)
    den = np.einsum("ij,ij->j", Yc, Yc)
    s0 = float(W.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        I = (Y.shape[0] / s0) * num / den
    I[~np.isfinite(I)] = np.nan
    return I


def moran_section_statistics(adatas: list, genes: list[str], radii: list[float],
                             *, composition_cols: Optional[Sequence[str]] = None,
                             residualize: bool = True) -> pd.DataFrame:
    rows = []
    for a in adatas:
        sid = str(a.obs["section_id"].iloc[0])
        pid = str(a.obs["patient_id"].iloc[0])
        cond = str(a.obs["condition"].iloc[0])
        coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
        Y0 = _dense_X(a, genes)
        if residualize:
            cols = composition_columns(a, composition_cols)
            if cols:
                C = a.obs[cols].to_numpy(dtype=np.float64)
                Y = residualize_composition(Y0, C)
            else:
                Y = Y0
        else:
            Y = Y0
        for r in radii:
            W = build_spatial_graph(coords, r)
            I = moran_i_multi(W, Y)
            rows.append(pd.DataFrame({"section_id": sid, "patient_id": pid,
                                      "condition": cond, "radius_um": r,
                                      "gene": genes, "moran_i": I,
                                      "graph_edges": int(W.nnz)}))
    return pd.concat(rows, ignore_index=True)


def run_moran(adatas: list, genes: list[str], radii: list[float], *,
              composition_cols: Optional[Sequence[str]] = None,
              residualize: bool = True, permutations: int = 2000,
              seed: int = 0, case_label: Optional[str] = None) -> dict:
    t0 = time.time()
    section_tab = moran_section_statistics(
        adatas, genes, radii, composition_cols=composition_cols,
        residualize=residualize)
    patients = sorted({str(a.obs["patient_id"].iloc[0]) for a in adatas})
    cond = {str(a.obs["patient_id"].iloc[0]): str(a.obs["condition"].iloc[0])
            for a in adatas}
    labels, case = case_labels([cond[p] for p in patients], case_label)

    out = []
    contrast = []
    for r, sub in section_tab.groupby("radius_um"):
        mat = _patient_matrix(sub, "moran_i", patients, genes)
        t, p = welch_t(mat, labels)
        t_perm, p_perm, perm_meta = patient_permutation_p(
            mat, labels, permutations=permutations, seed=seed)
        # Fine-vs-coarse contrast: I_radius - mean(other radii) per patient.
        other = section_tab[section_tab.radius_um != r]
        other_mat = _patient_matrix(other, "moran_i", patients, genes)
        contrast_mat = mat - other_mat
        tc, pc = welch_t(contrast_mat, labels)
        out.append(pd.DataFrame({
            "gene": genes, "radius_um": r,
            "mean_I": np.nanmean(mat, axis=0),
            "mean_I_condition0": np.nanmean(mat[labels == 0], axis=0),
            "mean_I_condition1": np.nanmean(mat[labels == 1], axis=0),
            "delta_I": np.nanmean(mat[labels == 1], axis=0)
            - np.nanmean(mat[labels == 0], axis=0),
            "t_patient": t, "p_patient": p,
            "fdr_patient": bh_fdr(p),
            "p_perm": p_perm, "fdr_perm": bh_fdr(p_perm),
            "delta_contrast": np.nanmean(contrast_mat[labels == 1], axis=0)
            - np.nanmean(contrast_mat[labels == 0], axis=0),
            "t_contrast": tc, "p_contrast": pc, "fdr_contrast": bh_fdr(pc),
        }))
        contrast.append(pd.DataFrame({
            "gene": genes, "radius_um": r, "delta_fine_vs_coarse": np.nanmean(
                contrast_mat[labels == 1], axis=0)
            - np.nanmean(contrast_mat[labels == 0], axis=0),
            "t": tc, "p": pc, "fdr": bh_fdr(pc)}))
    table = pd.concat(out, ignore_index=True)
    contrast_tab = pd.concat(contrast, ignore_index=True)
    n_sig = int((table["fdr_perm"] < 0.05).sum())
    n_sig_par = int((table["fdr_patient"] < 0.05).sum())
    is_balanced = int(labels.sum()) == int((~labels).sum())
    floor_num = 3.0 if is_balanced else 2.0
    return {"table": table, "contrast": contrast_tab,
            "section_table": section_tab,
            "summary": {"n_test": int(len(table)), "n_fdr05": n_sig,
                        "n_fdr05_patient_parametric": n_sig_par,
                        "permutation_p_floor": round(floor_num / (perm_meta["n_assignments"] + 1), 6),
                        "radii_um": radii,
                        "permutation": perm_meta,
                        "case_label": case,
                        "elapsed_sec": round(time.time() - t0, 2),
                        "composition_residualized": bool(residualize)}}


# --------------------------------------------------------------------------
# 2. Patient-level multi-distance variogram
# --------------------------------------------------------------------------
def variogram_bins(max_lag_um: float, n_bins: int = 6) -> np.ndarray:
    return np.linspace(0.0, max_lag_um, n_bins + 1)


def section_variogram(ad, genes: list[str], edges: np.ndarray,
                      *, max_pairs: int = 250_000, seed: int = 0,
                      chunk: int = 20_000) -> np.ndarray:
    coords = np.asarray(ad.obsm["spatial"], dtype=np.float64)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(float(edges[-1]), output_type="ndarray")
    if len(pairs) == 0:
        return np.full((len(edges) - 1, len(genes)), np.nan)
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = pairs[keep]
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(coords[i] - coords[j], axis=1)
    bin_idx = np.clip(np.digitize(d, edges) - 1, 0, len(edges) - 2)
    Y = _dense_X(ad, genes).astype(np.float32)
    sums = np.zeros((len(edges) - 1, len(genes)), dtype=np.float64)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    for start in range(0, len(pairs), chunk):
        sl = slice(start, start + chunk)
        dy = Y[i[sl]] - Y[j[sl]]
        sq = np.square(dy, dtype=np.float64)
        b = bin_idx[sl]
        for bi in range(len(edges) - 1):
            mask = b == bi
            if not mask.any():
                continue
            sums[bi] += sq[mask].sum(axis=0)
            counts[bi] += int(mask.sum())
    gamma = np.full_like(sums, np.nan)
    for bi in range(len(edges) - 1):
        if counts[bi] > 0:
            gamma[bi] = 0.5 * sums[bi] / counts[bi]
    return gamma


def run_variogram(adatas: list, genes: list[str], *,
                  max_lag_um: Optional[float] = None, n_bins: int = 6,
                  permutations: int = 2000, seed: int = 0,
                  case_label: Optional[str] = None) -> dict:
    t0 = time.time()
    nn = float(np.nanmedian([median_neighbor_distance(a) for a in adatas]))
    if max_lag_um is None:
        max_lag_um = max(6 * nn, 1.0)
    # Start at half the sampling pitch: lags below that have no spot pairs.
    lo = min(0.5 * nn, 0.9 * max_lag_um)
    edges = np.linspace(lo, max_lag_um, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rows = []
    for a in adatas:
        sid = str(a.obs["section_id"].iloc[0])
        pid = str(a.obs["patient_id"].iloc[0])
        cond = str(a.obs["condition"].iloc[0])
        g = section_variogram(a, genes, edges, seed=seed)
        for bi in range(n_bins):
            rows.append(pd.DataFrame({
                "section_id": sid, "patient_id": pid, "condition": cond,
                "bin": bi, "lag_center_um": centers[bi],
                "gene": genes, "semivariance": g[bi],
                "n_pairs": 0}))
    section_tab = pd.concat(rows, ignore_index=True)
    patients = sorted({str(a.obs["patient_id"].iloc[0]) for a in adatas})
    cond = {str(a.obs["patient_id"].iloc[0]): str(a.obs["condition"].iloc[0])
            for a in adatas}
    labels, case = case_labels([cond[p] for p in patients], case_label)

    out = []
    for bi in range(n_bins):
        sub = section_tab[section_tab.bin == bi]
        mat = _patient_matrix(sub, "semivariance", patients, genes)
        t, p = welch_t(mat, labels)
        tp, pp, meta = patient_permutation_p(mat, labels,
                                             permutations=permutations,
                                             seed=seed)
        out.append(pd.DataFrame({
            "gene": genes, "bin": bi,
            "lag_center_um": centers[bi],
            "mean_gamma": _nanmean(mat, axis=0),
            "delta_gamma": _nanmean(mat[labels == 1], axis=0)
            - _nanmean(mat[labels == 0], axis=0),
            "t_patient": t, "p_patient": p,
            "fdr_patient": bh_fdr(p),
            "p_perm": pp, "fdr_perm": bh_fdr(pp)}))
    table = pd.concat(out, ignore_index=True)

    # Short-range slope per gene per patient (first 3 bins), then patient t.
    slope_rows = []
    for pid in patients:
        for g in genes:
            sub = section_tab[(section_tab.patient_id == pid) & (section_tab.gene == g)]
            y = sub.sort_values("bin")["semivariance"].to_numpy()[:3]
            x = centers[:3]
            ok = np.isfinite(y)
            slope = np.polyfit(x[ok], y[ok], 1)[0] if ok.sum() >= 2 else np.nan
            slope_rows.append({"patient_id": pid, "gene": g, "slope": slope})
    slope_tab = pd.DataFrame(slope_rows)
    smat = _patient_matrix(slope_tab, "slope", patients, genes)
    st, sp_ = welch_t(smat, labels)
    stp, spp, _ = patient_permutation_p(smat, labels, permutations=permutations,
                                        seed=seed)
    slope_df = pd.DataFrame({"gene": genes, "mean_slope": _nanmean(smat, axis=0),
                             "t_patient": st, "p_patient": sp_,
                             "p_perm": spp, "fdr_perm": bh_fdr(spp)})
    return {"table": table, "slope": slope_df, "section_table": section_tab,
            "summary": {"n_test": int(len(table)),
                        "n_fdr05": int((table["fdr_perm"] < 0.05).sum()),
                        "n_fdr05_patient_parametric":
                            int((table["fdr_patient"] < 0.05).sum()),
                        "max_lag_um": max_lag_um, "n_bins": n_bins,
                        "case_label": case,
                        "elapsed_sec": round(time.time() - t0, 2)}}


# --------------------------------------------------------------------------
# 3. Pseudobulk mean DE: eBayes moderated t + NB/quasi-Poisson GLM
# --------------------------------------------------------------------------
def pseudobulk_matrix(adatas: list, genes: list[str]) -> tuple[np.ndarray, list[str], dict]:
    patients = []
    cond = {}
    acc = {}
    for a in adatas:
        pid = str(a.obs["patient_id"].iloc[0])
        cond[pid] = str(a.obs["condition"].iloc[0])
        if pid not in acc:
            acc[pid] = np.zeros(len(genes), dtype=np.float64)
            patients.append(pid)
        C = _counts(a, genes)
        acc[pid] += np.asarray(C.sum(axis=0)).ravel()
    patients = sorted(acc)
    Y = np.vstack([acc[p] for p in patients])
    return Y, patients, cond


def log_cpm(counts: np.ndarray) -> np.ndarray:
    lib = counts.sum(axis=1, keepdims=True)
    lib[lib <= 0] = 1
    return np.log2(counts / lib * 1e6 + 1.0)


def _trigamma(x: float) -> float:
    return float(_polygamma(1, x))


def _inv_trigamma(y: float) -> float:
    if y <= 0:
        return 1e-6
    lo, hi = 1e-6, 1e6
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _trigamma(mid) > y:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def squeeze_var(s2: np.ndarray, df: float) -> tuple[float, float]:
    """limma-style prior (d0, s0^2) from per-gene residual variances."""
    s2 = np.asarray(s2, dtype=float)
    ok = np.isfinite(s2) & (s2 > 0)
    if ok.sum() < 10:
        return 1e6, float(np.nanmedian(s2[ok])) if ok.any() else 1.0
    z = np.log(s2[ok])
    var_z = float(np.var(z, ddof=1))
    target = var_z - _trigamma(df / 2.0)
    if target <= 1e-8:
        d0 = 1e6
    else:
        d0 = max(1e-3, min(1e6, 2.0 * _inv_trigamma(target)))
    # limma's fitFDist parameterization.  For d0 -> Inf use the finite limit
    # exp(mean(e)); otherwise scale by digamma(d0/2)-log(d0/2) so d0*s02 stays
    # finite and the moderated variance does not explode.
    e = float(np.mean(z)) - float(_digamma(df / 2.0)) + math.log(df / 2.0)
    if d0 >= 1e5:
        s02 = float(np.exp(e))
    else:
        s02 = float(np.exp(e + float(_digamma(d0 / 2.0))
                           - math.log(d0 / 2.0)))
    return d0, s02


def ebayes_moderated_t(Y: np.ndarray, labels: np.ndarray) -> dict:
    """Limma/Smyth-style moderated t on a patient x gene matrix."""
    m = labels.astype(bool)
    n1, n2 = int(m.sum()), int((~m).sum())
    if n1 < 2 or n2 < 2:
        raise ValueError("Need >=2 patients per condition")
    x1, x2 = Y[m], Y[~m]
    m1, m2 = x1.mean(0), x2.mean(0)
    v1, v2 = x1.var(0, ddof=1), x2.var(0, ddof=1)
    s2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    df = n1 + n2 - 2
    effect = m1 - m2
    d0, s02 = squeeze_var(s2, df)
    s2_post = (d0 * s02 + df * s2) / (d0 + df)
    se = np.sqrt(s2_post * (1.0 / n1 + 1.0 / n2))
    t = np.divide(effect, se, out=np.full_like(effect, np.nan), where=se > 0)
    df_total = df + d0
    p = 2 * stats.t.sf(np.abs(t), df_total)
    # Ordinary pooled t for comparison.
    se_ord = np.sqrt(s2 * (1.0 / n1 + 1.0 / n2))
    t_ord = np.divide(effect, se_ord, out=np.full_like(effect, np.nan),
                      where=se_ord > 0)
    p_ord = 2 * stats.t.sf(np.abs(t_ord), df)
    return {"effect": effect, "t": t, "p": p, "t_ordinary": t_ord,
            "p_ordinary": p_ord, "s2": s2, "s2_post": s2_post,
            "prior_df": d0, "prior_s2": s02, "df_total": df_total}


def nb_glm_wald(counts: np.ndarray, labels: np.ndarray,
                lib_size: np.ndarray) -> dict:
    """Vectorized quasi-Poisson/NB-style GLM: counts ~ condition + offset.

    Uses IRLS on all genes simultaneously and Pearson-estimated dispersion,
    which is the standard NB-Wald approximation when a full per-gene NB MLE is
    too slow for a CPU baseline.
    """
    counts = np.asarray(counts, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    offset = np.log(np.maximum(lib_size, 1.0))
    P = counts.shape[0]
    X = np.column_stack([np.ones(P), labels])
    beta = np.zeros((2, counts.shape[1]))
    beta[0] = np.log((counts.sum(0) + 1.0) / (np.exp(offset).sum() + 1.0))
    for _ in range(100):
        eta = X @ beta + offset[:, None]
        mu = np.exp(np.clip(eta, -30, 30))
        w = mu
        # Offset is a known term, not a coefficient: subtract it from the
        # working response before weighted least squares on X.
        z = eta - offset[:, None] + (counts - mu) / np.maximum(mu, 1e-12)
        A00 = w.sum(0)
        A01 = (w * labels[:, None]).sum(0)
        A11 = (w * labels[:, None] ** 2).sum(0)
        b0 = (w * z).sum(0)
        b1 = (w * labels[:, None] * z).sum(0)
        det = A00 * A11 - A01 ** 2
        det = np.where(np.abs(det) < 1e-12, np.nan, det)
        nb0 = (A11 * b0 - A01 * b1) / det
        nb1 = (A00 * b1 - A01 * b0) / det
        delta = max(np.nanmax(np.abs(nb0 - beta[0])),
                    np.nanmax(np.abs(nb1 - beta[1])))
        beta = np.clip(np.vstack([nb0, nb1]), -30, 30)
        if np.isfinite(delta) and delta < 1e-8:
            break
    eta = X @ beta + offset[:, None]
    mu = np.exp(np.clip(eta, -30, 30))
    pearson = ((counts - mu) ** 2 / np.maximum(mu, 1e-12)).sum(0) / max(P - 2, 1)
    phi_raw = np.clip(pearson, 1e-4, 1e6)
    # Empirical-Bayes style shrinkage of the per-gene dispersion toward the
    # cohort median (prior df = 4) to avoid unstable extreme estimates with n=6.
    prior_df = 4.0
    phi_med = float(np.median(phi_raw))
    phi = ((P - 2) * phi_raw + prior_df * phi_med) / (P - 2 + prior_df)
    A00 = mu.sum(0)
    A01 = (mu * labels[:, None]).sum(0)
    A11 = (mu * labels[:, None] ** 2).sum(0)
    det = A00 * A11 - A01 ** 2
    se = np.sqrt(np.divide(A00, det, out=np.full_like(det, np.nan),
                           where=det > 0) * phi)
    # Zero counts in either group cause complete separation; flag, do not trust.
    g0 = counts[labels == 0].sum(0)
    g1 = counts[labels == 1].sum(0)
    valid = (g0 > 0) & (g1 > 0)
    logfc = np.where(valid, beta[1] / math.log(2.0), np.nan)  # log2 fold-change
    t = np.divide(logfc, se / math.log(2.0),
                  out=np.full_like(logfc, np.nan), where=se > 0)
    p = 2 * stats.t.sf(np.abs(t), max(P - 2, 1))
    t[~valid] = np.nan
    p[~valid] = np.nan
    return {"logFC": logfc, "dispersion": phi, "t": t, "p": p,
            "se": se / math.log(2.0), "valid": valid}


def run_pseudobulk(adatas: list, genes: list[str], *,
                   min_total_counts: float = 10.0,
                   case_label: Optional[str] = None) -> dict:
    t0 = time.time()
    counts, patients, cond = pseudobulk_matrix(adatas, genes)
    keep = counts.sum(axis=0) >= min_total_counts
    g = [gene for gene, k in zip(genes, keep) if k]
    counts = counts[:, keep]
    labels, case = case_labels([cond[p] for p in patients], case_label)
    logcpm = log_cpm(counts)
    eb = ebayes_moderated_t(logcpm, labels)
    lib = counts.sum(axis=1)
    glm = nb_glm_wald(counts, labels, lib)
    table = pd.DataFrame({
        "gene": g,
        "logFC_pseudobulk": eb["effect"],
        "t_ebayes": eb["t"], "p_ebayes": eb["p"],
        "fdr_ebayes": bh_fdr(eb["p"]),
        "t_ordinary": eb["t_ordinary"], "p_ordinary": eb["p_ordinary"],
        "prior_df": eb["prior_df"], "prior_s2": eb["prior_s2"],
        "logFC_nbglm": glm["logFC"], "dispersion": glm["dispersion"],
        "t_nbglm": glm["t"], "p_nbglm": glm["p"],
        "fdr_nbglm": bh_fdr(glm["p"]),
    }).sort_values("p_ebayes")
    return {"table": table,
            "pseudobulk_counts": pd.DataFrame(counts, index=patients,
                                              columns=g),
            "summary": {"n_test": int(len(table)),
                        "n_fdr05_ebayes": int((table["fdr_ebayes"] < 0.05).sum()),
                        "n_fdr05_nbglm": int((table["fdr_nbglm"] < 0.05).sum()),
                        "prior_df": eb["prior_df"], "prior_s2": eb["prior_s2"],
                        "patients": patients, "case_label": case,
                        "elapsed_sec": round(time.time() - t0, 2)}}


# --------------------------------------------------------------------------
# 4. Naive pseudo-replicated spot-level tests + Type-I calibration demo
# --------------------------------------------------------------------------
def naive_spot_wilcoxon(adatas: list, genes: list[str],
                        *, max_spots: int = 30_000, seed: int = 0,
                        case_label: Optional[str] = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    Xs, conds = [], []
    for a in adatas:
        X = _dense_X(a, genes)
        c = np.repeat(str(a.obs["condition"].iloc[0]), a.n_obs)
        Xs.append(X)
        conds.append(c)
    X = np.vstack(Xs)
    c = np.concatenate(conds)
    if X.shape[0] > max_spots:
        idx = rng.choice(X.shape[0], max_spots, replace=False)
        X, c = X[idx], c[idx]
    is_case, case = case_labels(c, case_label)
    rows = []
    for gi, gene in enumerate(genes):
        x0 = X[~is_case, gi]
        x1 = X[is_case, gi]
        if len(x0) < 3 or len(x1) < 3 or np.allclose(x0, x0[0]) and np.allclose(x1, x1[0]):
            p = np.nan
        else:
            p = stats.mannwhitneyu(x1, x0, alternative="two-sided",
                                   method="asymptotic").pvalue
        rows.append({"gene": gene, "p_spot_wilcoxon": p,
                     "delta_spot_mean": float(np.mean(x1) - np.mean(x0)),
                     "n_case_spots": int(is_case.sum()),
                     "n_control_spots": int((~is_case).sum())})
    tab = pd.DataFrame(rows)
    tab["fdr_spot_wilcoxon"] = bh_fdr(tab["p_spot_wilcoxon"].to_numpy())
    return tab


def naive_section_moran(adatas: list, genes: list[str],
                        radii: list[float],
                        case_label: Optional[str] = None) -> pd.DataFrame:
    """Per-section Moran's I, then treat sections as independent replicates."""
    sec = moran_section_statistics(adatas, genes, radii, residualize=False)
    rows = []
    for r, sub in sec.groupby("radius_um"):
        mat = sub.pivot_table(index="section_id", columns="gene",
                              values="moran_i", aggfunc="mean")
        labels = sub.groupby("section_id")["condition"].first()
        lab, _case = case_labels([str(labels[s]) for s in mat.index], case_label)
        t, p = welch_t(mat.to_numpy(), lab)
        rows.append(pd.DataFrame({"gene": genes, "radius_um": r,
                                  "t_section": t, "p_section": p,
                                  "fdr_section": bh_fdr(p),
                                  "n_sections": len(mat)}))
    return pd.concat(rows, ignore_index=True)


def null_calibration_demo(*, n_genes: int = 200, n_per_group: int = 3,
                          n_sections: int = 2, side: int = 20,
                          spacing_um: float = 100.0, tau: float = 1.2,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    """Simulate a strict null with strong patient effects and compare FPRs.

    The naive spot-level Wilcoxon pools all spots; the patient-level test uses
    pseudobulk log-CPM with 3 vs 3 patients.  Any excess naive rejection is
    pure pseudo-replication.
    """
    rng = np.random.default_rng(seed)
    genes = [f"null_g{i:03d}" for i in range(n_genes)]
    n_spots = side * side
    xs, ys = np.meshgrid(np.arange(side) * spacing_um,
                         np.arange(side) * spacing_um)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    base = rng.lognormal(mean=2.0, sigma=0.8, size=n_genes)
    patient_effects = rng.normal(0, tau, size=(2 * n_per_group, n_genes))
    cond = np.array([0] * n_per_group + [1] * n_per_group)
    Xs, cs, pids, sids = [], [], [], []
    for p in range(2 * n_per_group):
        for s in range(n_sections):
            mu = np.tile(base, (n_spots, 1)) * np.exp(
                patient_effects[p][None, :]
                + rng.normal(0, 0.15, size=(1, n_genes)))
            # NB via Poisson-Gamma mixture.
            shape = 5.0
            lam = rng.gamma(shape, mu / shape)
            counts = rng.poisson(lam)
            Xs.append(np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4))
            cs.append(np.repeat(cond[p], n_spots))
            pids.append(np.repeat(f"P{p}", n_spots))
            sids.append(np.repeat(f"P{p}_S{s}", n_spots))
    X = np.vstack(Xs)
    c = np.concatenate(cs)
    pid = np.concatenate(pids)
    sid = np.concatenate(sids)

    is_case = c == 1
    p_naive = []
    for gi in range(n_genes):
        p_naive.append(stats.mannwhitneyu(
            X[is_case, gi], X[~is_case, gi], alternative="two-sided",
            method="asymptotic").pvalue)
    p_naive = np.array(p_naive)

    # Patient-level pseudobulk (sum of expm1 expression as a proxy for counts).
    pb = np.zeros((2 * n_per_group, n_genes))
    for p in range(2 * n_per_group):
        pb[p] = X[pid == f"P{p}"].sum(axis=0)
    lab = cond.astype(bool)
    _, p_patient = welch_t(log_cpm(pb), lab)

    return {"alpha": alpha,
            "n_genes": n_genes,
            "naive_fpr": float(np.nanmean(p_naive < alpha)),
            "patient_fpr": float(np.nanmean(p_patient < alpha)),
            "naive_median_p": float(np.nanmedian(p_naive)),
            "patient_median_p": float(np.nanmedian(p_patient)),
            "tau_patient_sd": tau,
            "note": ("Under the strict null, naive spot pooling rejects far above "
                     "alpha because patient-level shifts are treated as independent "
                     "spot evidence (pseudo-replication).")}


def run_naive(adatas: list, genes: list[str], radii: list[float], *,
              calibration: bool = True, seed: int = 0,
              case_label: Optional[str] = None) -> dict:
    t0 = time.time()
    tab = naive_spot_wilcoxon(adatas, genes, seed=seed,
                              case_label=case_label)
    sec = naive_section_moran(adatas, genes, radii, case_label=case_label)
    cal = null_calibration_demo(seed=seed) if calibration else None
    out = tab.merge(sec, on="gene", how="left")
    return {"table": out, "calibration": cal,
            "summary": {"n_test": int(len(out)),
                        "n_genes_spot_wilcoxon": int(len(tab)),
                        "n_fdr05_spot": int((tab["fdr_spot_wilcoxon"] < 0.05).sum()),
                        "n_fdr05_section_moran": int((out["fdr_section"] < 0.05).sum()),
                        "elapsed_sec": round(time.time() - t0, 2)}}


# --------------------------------------------------------------------------
# 5. Cluster-domain interaction (Python DESpace-like)
# --------------------------------------------------------------------------
def assign_domains(adatas: list, k: int = 5, seed: int = 0) -> list[np.ndarray]:
    labels = []
    for a in adatas:
        coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
        Z = StandardScaler().fit_transform(coords)
        kk = min(k, max(2, a.n_obs // 20))
        km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(Z)
        labels.append(km.labels_.astype(int))
    return labels


def domain_pseudobulk(adatas: list, genes: list[str], k: int,
                      seed: int = 0) -> tuple[np.ndarray, list[str], list[int], dict]:
    labels = assign_domains(adatas, k=k, seed=seed)
    patients, cond = [], {}
    for a in adatas:
        pid = str(a.obs["patient_id"].iloc[0])
        cond[pid] = str(a.obs["condition"].iloc[0])
        if pid not in patients:
            patients.append(pid)
    patients = sorted(patients)
    P = len(patients)
    Y = np.zeros((P, k, len(genes)), dtype=np.float64)
    N = np.zeros((P, k), dtype=int)
    for a, dom in zip(adatas, labels):
        pid = str(a.obs["patient_id"].iloc[0])
        pi = patients.index(pid)
        C = _counts(a, genes)
        for d in range(k):
            m = dom == d
            if m.sum() == 0:
                continue
            Y[pi, d] += np.asarray(C[m].sum(axis=0)).ravel()
            N[pi, d] += int(m.sum())
    # A patient-domain cell is usable when it has >=10 spots.
    Y[N < 10] = np.nan
    lib = np.nansum(Y, axis=(1, 2), keepdims=True)
    logcpm = np.log2(Y / np.maximum(lib, 1) * 1e6 + 1.0)
    # Drop patients missing any domain (balanced design keeps the F-test clean).
    complete = np.isfinite(logcpm).all(axis=(1, 2))
    kept_patients = [p for p, ok in zip(patients, complete) if ok]
    return logcpm[complete], kept_patients, [cond[p] for p in kept_patients], \
        {"k": k, "n_dropped_patients": int((~complete).sum()),
         "domain_sizes": N.tolist(), "labels": [l.tolist() for l in labels]}


def domain_interaction_test(logcpm: np.ndarray, patients: list[str],
                            conditions: list[str], k: int,
                            case_label: Optional[str] = None) -> dict:
    """Within-patient centered OLS with domain + condition:domain terms."""
    P = logcpm.shape[0]
    G = logcpm.shape[2]
    Y = logcpm.reshape(P * k, G)
    # Center within patient: removes patient intercept and condition main effect.
    Ym = Y.reshape(P, k, G)
    Yc = (Ym - Ym.mean(axis=1, keepdims=True)).reshape(P * k, G)
    patient_idx = np.repeat(np.arange(P), k)
    cond, _case = case_labels(conditions, case_label)
    cond = cond.astype(np.float64)
    # Design: domain dummies (k-1, no intercept) + condition x domain (k-1).
    D = np.zeros((P * k, 2 * (k - 1)))
    for p in range(P):
        for d in range(k):
            row = p * k + d
            if d < k - 1:
                D[row, d] = 1.0
                D[row, (k - 1) + d] = cond[p]
    rank = np.linalg.matrix_rank(D)
    beta, *_ = np.linalg.lstsq(D, Yc, rcond=None)
    resid = Yc - D @ beta
    df2 = Yc.shape[0] - rank
    if df2 <= 0:
        raise ValueError("Insufficient residual df for domain interaction")
    # F test on the interaction block.
    idx_int = list(range(k - 1, 2 * (k - 1)))
    Yhat_int = D[:, idx_int] @ beta[idx_int]
    ss_int = (Yhat_int ** 2).sum(axis=0)
    ss_res = (resid ** 2).sum(axis=0)
    df1 = k - 1
    F = (ss_int / df1) / np.maximum(ss_res / df2, 1e-12)
    p = stats.f.sf(F, df1, df2)
    return {"F": F, "p": p, "df1": int(df1), "df2": int(df2),
            "rank": int(rank), "interaction_effects": beta[idx_int]}


def run_domain(adatas: list, genes: list[str], k: int = 5,
               seed: int = 0, case_label: Optional[str] = None) -> dict:
    t0 = time.time()
    logcpm, patients, conditions, meta = domain_pseudobulk(
        adatas, genes, k=k, seed=seed)
    if len(patients) < 4:
        raise ValueError("Need >=4 complete patients for domain interaction")
    res = domain_interaction_test(logcpm, patients, conditions, k,
                                  case_label=case_label)
    table = pd.DataFrame({
        "gene": genes,
        "F_interaction": res["F"],
        "p_interaction": res["p"],
        "fdr_interaction": bh_fdr(res["p"]),
        "df1": res["df1"], "df2": res["df2"],
    }).sort_values("p_interaction")
    return {"table": table,
            "interaction_effects": pd.DataFrame(res["interaction_effects"].T,
                                                index=genes),
            "summary": {"n_test": int(len(table)),
                        "n_fdr05": int((table["fdr_interaction"] < 0.05).sum()),
                        "k_domains": int(k), "n_patients_used": len(patients),
                        "dropped_patients": meta["n_dropped_patients"],
                        "elapsed_sec": round(time.time() - t0, 2)}}


# --------------------------------------------------------------------------
# Synthetic self-test cohort
# --------------------------------------------------------------------------
def simulate_cohort(*, n_per_group: int = 3, sections_per_patient: int = 2,
                    side: int = 25, spacing_um: float = 100.0,
                    n_genes: int = 400, n_spatial_genes: int = 50,
                    n_mean_genes: int = 50, seed: int = 0):
    import anndata as ad

    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(n_genes)]
    xs, ys = np.meshgrid(np.arange(side) * spacing_um,
                         np.arange(side) * spacing_um)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    n_spots = coords.shape[0]
    base = rng.lognormal(2.2, 0.7, n_genes)
    spatial_genes = np.arange(n_spatial_genes)
    mean_genes = np.arange(n_spatial_genes, n_spatial_genes + n_mean_genes)
    patient_eff = rng.normal(0, 0.45, size=(2 * n_per_group, n_genes))
    # Spatial template: wavelength 800 um (> 2x the 100 um spot pitch, so
    # adjacent spots are positively correlated and Moran's I is well-defined).
    lam = 800.0
    phase = rng.uniform(0, 2 * np.pi, size=2 * n_per_group)
    template = np.sin(2 * np.pi * coords[:, 0] / lam + 0.5
                      * np.sin(2 * np.pi * coords[:, 1] / lam))

    adatas = []
    for p in range(2 * n_per_group):
        condition = "AD" if p >= n_per_group else "control"
        for s in range(sections_per_patient):
            mu = np.tile(base, (n_spots, 1)) * \
                np.exp(patient_eff[p][None, :] +
                       rng.normal(0, 0.12, size=(1, n_genes)))
            mu[:, spatial_genes] *= 2.0  # detectable baseline for spatial genes
            if condition == "AD":
                # Physical-scale spatial remodeling in the AD group only.
                mu[:, spatial_genes] *= np.exp(
                    1.6 * template[:, None] *
                    rng.lognormal(0, 0.1, size=(1, n_spatial_genes)))
                mu[:, mean_genes] *= rng.lognormal(2.0, 0.15,
                                                   size=(1, n_mean_genes))
            shape = 6.0
            lam_nb = rng.gamma(shape, mu / shape)
            counts = rng.poisson(lam_nb).astype(np.int32)
            counts[:, counts.sum(axis=0) == 0] = 0
            A = ad.AnnData(X=sp.csr_matrix(counts))
            A.var_names = genes
            A.obs_names = [f"P{p}_S{s}_{i}" for i in range(n_spots)]
            A.obs["patient_id"] = f"P{p}"
            A.obs["section_id"] = f"P{p}_S{s}"
            A.obs["condition"] = condition
            A.obsm["spatial"] = coords.copy()
            A.layers["counts"] = sp.csr_matrix(counts)
            totals = counts.sum(1, keepdims=True).astype(np.float64)
            A.X = sp.csr_matrix(np.log1p(counts / np.maximum(totals, 1) * 1e4))
            A.uns["spatial_units"] = {"obsm_spatial_units": "micrometres",
                                      "conversion": "synthetic grid pitch"}
            adatas.append(A)
    return adatas, {"genes": genes, "spatial_genes": spatial_genes.tolist(),
                    "mean_genes": mean_genes.tolist(),
                    "n_per_group": n_per_group,
                    "sections_per_patient": sections_per_patient}


# --------------------------------------------------------------------------
# Runner / output
# --------------------------------------------------------------------------
def write_outputs(outdir: Path, results: dict, summary: dict) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, res in results.items():
        for key in ("table", "contrast", "slope", "section_table",
                    "interaction_effects"):
            if key in res and isinstance(res[key], pd.DataFrame):
                f = outdir / f"{name}_{key}.csv.gz"
                res[key].to_csv(f, index=False, compression="gzip")
                written[f"{name}_{key}"] = {"path": str(f),
                                            "rows": int(len(res[key]))}
        if "calibration" in res and res["calibration"]:
            f = outdir / f"{name}_calibration.json"
            f.write_text(json.dumps(res["calibration"], indent=2), encoding="utf-8")
            written[f"{name}_calibration"] = str(f)
    summary["outputs"] = written
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return written


def run_all(adatas: list, *, max_genes: int = 300,
            radii: Optional[list[float]] = None,
            max_lag_um: Optional[float] = None,
            n_bins: int = 6, k_domains: int = 5,
            permutations: int = 2000, seed: int = 0,
            modules: Optional[Sequence[str]] = None,
            genes: Optional[Sequence[str]] = None,
            composition_cols: Optional[Sequence[str]] = None,
            residualize: bool = True,
            case_label: Optional[str] = None) -> tuple[dict, dict]:
    t0 = time.time()
    modules = list(modules) if modules else ["moran", "variogram", "pseudobulk",
                                             "naive", "domain"]
    design = describe_cohort(adatas)
    gene_list = select_genes(adatas, max_genes=max_genes, genes=genes)
    radii = radii or default_radii(adatas)
    results, summaries = {}, {}

    if "moran" in modules:
        results["moran"] = run_moran(
            adatas, gene_list, radii, composition_cols=composition_cols,
            residualize=residualize, permutations=permutations, seed=seed,
            case_label=case_label)
        summaries["moran"] = results["moran"]["summary"]
        print(f"[moran] {len(gene_list)} genes x {len(radii)} radii; "
              f"perm-FDR<0.05={results['moran']['summary']['n_fdr05']} "
              f"patient-t-FDR<0.05="
              f"{results['moran']['summary']['n_fdr05_patient_parametric']}")
    if "variogram" in modules:
        results["variogram"] = run_variogram(
            adatas, gene_list, max_lag_um=max_lag_um, n_bins=n_bins,
            permutations=permutations, seed=seed, case_label=case_label)
        summaries["variogram"] = results["variogram"]["summary"]
        print(f"[variogram] perm-FDR<0.05="
              f"{results['variogram']['summary']['n_fdr05']} patient-t-FDR<0.05="
              f"{results['variogram']['summary']['n_fdr05_patient_parametric']}")
    if "pseudobulk" in modules:
        # Mean DE is cheap at the patient level: use the full shared gene universe.
        results["pseudobulk"] = run_pseudobulk(
            adatas, common_genes(adatas), case_label=case_label)
        summaries["pseudobulk"] = results["pseudobulk"]["summary"]
        print(f"[pseudobulk] eBayes FDR<0.05: "
              f"{results['pseudobulk']['summary']['n_fdr05_ebayes']}")
    if "naive" in modules:
        results["naive"] = run_naive(adatas, gene_list, radii, seed=seed,
                                     case_label=case_label)
        summaries["naive"] = results["naive"]["summary"]
        if results["naive"].get("calibration"):
            summaries["naive"]["calibration"] = results["naive"]["calibration"]
        print(f"[naive] spot-level FDR<0.05: "
              f"{results['naive']['summary']['n_fdr05_spot']} "
              f"(pseudo-replicated)")
    if "domain" in modules:
        results["domain"] = run_domain(adatas, gene_list, k=k_domains,
                                       seed=seed, case_label=case_label)
        summaries["domain"] = results["domain"]["summary"]
        print(f"[domain] interaction FDR<0.05: "
              f"{results['domain']['summary']['n_fdr05']}")

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design": design,
        "genes_tested": len(gene_list),
        "radii_um": radii,
        "case_label": infer_case_label(
            [str(a.obs["condition"].iloc[0]) for a in adatas], case_label),
        "modules": summaries,
        "elapsed_sec": round(time.time() - t0, 2),
        "units": "obsm['spatial'] assumed micrometres",
    }
    return results, summary


def self_test(outdir: Path, *, seed: int = 0) -> dict:
    print("[self-test] simulating 6 patients x 2 sections ...")
    adatas, truth = simulate_cohort(seed=seed)
    results, summary = run_all(
        adatas, max_genes=120, permutations=200, n_bins=4,
        k_domains=4, seed=seed, modules=None)
    summary["self_test"] = {
        "synthetic_truth": truth,
        "checks": {},
    }
    checks = summary["self_test"]["checks"]

    # 1) Every module produced a non-empty table.
    for name in ("moran", "variogram", "pseudobulk", "naive", "domain"):
        checks[f"{name}_nonempty"] = bool(
            results.get(name, {}).get("table") is not None
            and len(results[name]["table"]) > 0)

    # 2) Type-I inflation demo: naive FPR >> patient-level FPR under the null.
    cal = results["naive"].get("calibration") or {}
    checks["naive_fpr"] = cal.get("naive_fpr")
    checks["patient_fpr"] = cal.get("patient_fpr")
    checks["naive_inflated"] = bool(
        cal.get("naive_fpr", 0) > cal.get("patient_fpr", 1) + 0.10)

    # 3) Mean-shift genes should rank near the top of pseudobulk DE.
    pb = results["pseudobulk"]["table"]
    meanset = {truth["genes"][i] for i in truth["mean_genes"]}
    top50 = set(pb.head(max(10, len(meanset)))["gene"])
    checks["pseudobulk_mean_genes_enriched"] = len(meanset & top50) >= len(meanset) // 2

    # 4) Spatial genes should show higher Moran's I in AD than controls.
    mor = results["moran"]["table"]
    top_radius = sorted(mor["radius_um"].unique())[len(mor["radius_um"].unique()) // 2]
    sub = mor[mor.radius_um == top_radius].set_index("gene")
    spatial = [truth["genes"][i] for i in truth["spatial_genes"]
               if truth["genes"][i] in sub.index]
    delta_spatial = sub.loc[spatial, "delta_I"].mean() if spatial else np.nan
    delta_null = sub.drop(index=spatial, errors="ignore")["delta_I"].mean()
    checks["moran_spatial_delta"] = float(delta_spatial)
    checks["moran_null_delta"] = float(delta_null)
    checks["moran_spatial_signal"] = bool(delta_spatial > delta_null)

    write_outputs(outdir, results, summary)
    summary["self_test"]["passed"] = all(
        v for k, v in checks.items() if isinstance(v, bool))
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["self_test"], indent=2, ensure_ascii=False))
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=None,
                    help="processed cohort directory or .h5ad file")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory under data/derived/")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--max-genes", type=int, default=300)
    ap.add_argument("--genes", nargs="*", default=None)
    ap.add_argument("--radii-um", nargs="*", type=float, default=None)
    ap.add_argument("--max-lag-um", type=float, default=None)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--k-domains", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--modules", nargs="*", default=None,
                    choices=["moran", "variogram", "pseudobulk", "naive", "domain"])
    ap.add_argument("--composition-cols", nargs="*", default=None)
    ap.add_argument("--no-residualize", action="store_true")
    ap.add_argument("--case-label", default=None,
                    help="condition value treated as case (default: infer)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.self_test:
        outdir = args.out or (DERIVED_DIR / "baselines_selftest")
        summary = self_test(outdir, seed=args.seed)
        return 0 if summary["self_test"]["passed"] else 1
    if args.cohort is None:
        ap.error("--cohort is required unless --self-test")

    adatas, design = load_cohort(args.cohort)
    outdir = args.out or (DERIVED_DIR / f"baselines_{Path(args.cohort).name}")
    print(f"[cohort] {design['n_sections']} sections, "
          f"{design['n_patients']} patients, conditions={design['condition_counts']}")
    results, summary = run_all(
        adatas, max_genes=args.max_genes, radii=args.radii_um,
        max_lag_um=args.max_lag_um, n_bins=args.bins,
        k_domains=args.k_domains, permutations=args.permutations,
        seed=args.seed, modules=args.modules, genes=args.genes,
        composition_cols=args.composition_cols,
        residualize=not args.no_residualize,
        case_label=args.case_label)
    write_outputs(outdir, results, summary)
    print(f"[done] outputs -> {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
