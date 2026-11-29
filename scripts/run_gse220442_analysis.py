"""Prepare GM/WM biological boundary collar + run PhysWave on real human AD Visium cohort (GSE220442)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from run_real_cohort import inference, write_json
from summarize_ad_discoveries import AD_PATHWAYS, ad_pathway_sections

ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
RAW_PROC_DIR = ROOT / "data/processed/GSE220442"
READY_DIR = ROOT / "data/derived/GSE220442_ready"
OUT_JSON = ROOT / "results/ad_gse220442_physwave.json"
EXPLORER_JSON = ROOT / "results/ad_gse220442_explorer.json"
PATHWAY_JSON = ROOT / "results/ad_gse220442_pathways.json"


def _compute_gm_wm_collar(adata: ad.AnnData, collar_radius_um: float = 220.0) -> tuple[np.ndarray, np.ndarray]:
    """Identify biological Gray-Matter / White-Matter interface collar, excluding outer acquisition edges."""
    xy = np.asarray(adata.obsm["spatial"], dtype=float)
    layers = adata.obs["layer"].astype(str).to_numpy()
    is_wm = layers == "White Matter"
    is_gm = np.isin(layers, ["Layer 1", "Layer 2", "Layer 3", "Layer 4", "Layer 5", "Layer 6"])

    # Detect outer acquisition edge spots via Visium neighbor degree (< 6 hex neighbors)
    ij = adata.obs[["array_row", "array_col"]].to_numpy(int)
    lookup = {(int(r), int(c)): idx for idx, (r, c) in enumerate(ij)}
    deg = np.zeros(len(ij), dtype=int)
    for idx, (r, c) in enumerate(ij):
        for dr, dc in ((0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            if (r + dr, c + dc) in lookup:
                deg[idx] += 1
    is_acq_edge = deg < 6

    tree_wm = cKDTree(xy[is_wm]) if is_wm.any() else None
    tree_gm = cKDTree(xy[is_gm]) if is_gm.any() else None

    collar = np.zeros(len(xy), dtype=bool)
    if tree_wm is not None and tree_gm is not None:
        d_to_wm, _ = tree_wm.query(xy, k=1)
        d_to_gm, _ = tree_gm.query(xy, k=1)
        # Spots within collar_radius_um of the opposite tissue compartment, excluding acquisition edge
        near_interface = (is_gm & (d_to_wm <= collar_radius_um)) | (is_wm & (d_to_gm <= collar_radius_um))
        collar = near_interface & (~is_acq_edge)
    interior = (is_gm | is_wm) & (~collar) & (~is_acq_edge)
    return collar, interior


def prepare_filtered_cohort(top_n_genes: int = 2500) -> list[Path]:
    READY_DIR.mkdir(parents=True, exist_ok=True)
    slide_files = sorted(
        p for p in RAW_PROC_DIR.glob("GSE220442_*.h5ad") if not p.name.endswith("_cohort.h5ad")
    )
    assert len(slide_files) == 6, f"Expected 6 slides, found {len(slide_files)}"

    adatas = [ad.read_h5ad(p) for p in slide_files]
    common_genes = adatas[0].var_names
    for a in adatas[1:]:
        common_genes = common_genes.intersection(a.var_names)

    # Select top reliably expressed genes + all curated AD pathway genes
    det_frac = np.zeros(len(common_genes), dtype=float)
    mean_cp10k = np.zeros(len(common_genes), dtype=float)
    for a in adatas:
        sub = a[:, common_genes]
        X = sparse.csr_matrix(sub.layers["counts"], dtype=float)
        lib = np.asarray(X.sum(axis=1)).ravel()
        lib = np.maximum(lib, 1.0)
        det_frac += np.asarray((X > 0).mean(axis=0)).ravel() / len(adatas)
        rate = X.multiply((10000.0 / lib)[:, None])
        mean_cp10k += np.asarray(rate.mean(axis=0)).ravel() / len(adatas)

    pathway_genes = {g for pw_map in AD_PATHWAYS.values() for g in pw_map}
    eligible = det_frac >= 0.05
    score = np.where(eligible, mean_cp10k, -1.0)
    top_idx = np.argsort(-score)[:top_n_genes]
    keep_mask = np.zeros(len(common_genes), dtype=bool)
    keep_mask[top_idx] = eligible[top_idx]
    for i, g in enumerate(common_genes):
        if g in pathway_genes:
            keep_mask[i] = True

    selected_genes = common_genes[keep_mask]
    print(f"SELECTED_GENES: {len(selected_genes)} (from {len(common_genes)} common genes)")

    out_paths: list[Path] = []
    for p, a in zip(slide_files, adatas):
        sub = a[:, selected_genes].copy()
        collar, interior = _compute_gm_wm_collar(sub, collar_radius_um=220.0)
        sub.obs["gm_wm_collar"] = collar
        sub.obs["gm_wm_interior"] = interior
        # Clean layer string without NaN
        sub.obs["layer_clean"] = sub.obs["layer"].astype(str).fillna("Unknown")
        out_p = READY_DIR / p.name
        sub.write_h5ad(out_p)
        out_paths.append(out_p)
        print(
            f"  {p.name}: spots={sub.n_obs}, cond={sub.obs['condition'].iloc[0]}, "
            f"collar={int(collar.sum())}, interior={int(interior.sum())}"
        )
    return out_paths


def run_cli_cohort() -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("run_real_cohort.py")),
        "--input-dir", str(READY_DIR),
        "--cohort-name", "GSE220442_AD_MTG_Visium",
        "--wavelengths", "250", "600", "1400",
        "--condition-col", "condition",
        "--case-label", "AD",
        "--ctrl-label", "control",
        "--patient-col", "patient_id",
        "--section-col", "section_id",
        "--composition-key", "layer_clean",
        "--boundary-col", "gm_wm_collar",
        "--interior-col", "gm_wm_interior",
        "--assay", "counts",
        "--mesh", "visium",
        "--footprint-um", "55.0",
        "--trace-mode", "auto",
        "--probes", "96",
        "--block-size", "64",
        "--seed", "20261124",
        "--out-json", str(OUT_JSON),
        "--explorer-json", str(EXPLORER_JSON),
    ]
    print("RUNNING:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_pathway_analysis() -> None:
    sections, coverage = ad_pathway_sections(READY_DIR)
    waves = sorted(sections.wavelength.unique().tolist())
    labels = sections.groupby("patient_id").group.first().sort_index()
    options = SimpleNamespace(wavelengths=waves, fine_wavelengths=[waves[0]],
                              coarse_wavelengths=[waves[-1]], draws=1999, exact_limit=20000,
                              seed=20261124)
    payload = {"cohort": "GSE220442_AD_MTG_Visium", "wavelengths_um": waves,
               "pathway_gene_counts": coverage}
    for endpoint in ("debiased", "boundary_debiased"):
        payload[endpoint], _ = inference(sections, endpoint, options, list(labels.index),
                                         labels.to_numpy(), sorted(coverage))
    write_json(PATHWAY_JSON, payload)


def main() -> None:
    prepare_filtered_cohort(top_n_genes=2500)
    run_cli_cohort()
    run_pathway_analysis()


if __name__ == "__main__":
    main()
