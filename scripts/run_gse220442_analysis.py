"""Prepare GM/WM biological boundary collar + run PhysWave on real human AD Visium cohort (GSE220442)."""
from __future__ import annotations

import glob
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str((Path(__file__).resolve().parent.parent / r"src")))
import physwave as pw

RAW_PROC_DIR = (Path(__file__).resolve().parent.parent / r"data\processed\GSE220442")
READY_DIR = (Path(__file__).resolve().parent.parent / r"data\derived\GSE220442_ready")
OUT_JSON = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_physwave.json")
EXPLORER_JSON = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_explorer.json")
PATHWAY_JSON = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_pathways.json")
PY_EXE = (Path(__file__).resolve().parent.parent / r".venv\Scripts\python.exe")

# Canonical AD neurobiology pathway gene sets (fixed external curated markers)
AD_PATHWAYS: dict[str, dict[str, float]] = {
    "Microglia_Neuroinflammation": {
        g: 1.0 for g in ["TYROBP", "TREM2", "C1QA", "C1QB", "C1QC", "AIF1", "CD68", "SPP1", "APOE", "CST3", "CTSS", "LAPTM5"]
    },
    "Reactive_Astrogliosis": {
        g: 1.0 for g in ["GFAP", "AQP4", "VIM", "CHI3L1", "SERPINA3", "CLU", "S100B", "ALDOC", "SLC1A2", "SLC1A3", "GJA1", "MT2A"]
    },
    "Synaptic_Excitatory": {
        g: 1.0 for g in ["SNAP25", "SYT1", "NRGN", "CAMK2A", "VSNL1", "OLFM1", "SLC17A7", "SYN1", "SYP", "GRIN1", "ENC1", "HPCAL1"]
    },
    "Oligodendrocyte_Myelin": {
        g: 1.0 for g in ["MBP", "PLP1", "MOBP", "MOG", "MAG", "CNP", "CLDN11", "ERMN", "TF", "CRYAB", "BCAS1", "OPALIN"]
    },
    "Axonal_Cytoskeleton": {
        g: 1.0 for g in ["NEFL", "NEFM", "NEFH", "MAPT", "STMN2", "TUBB2A", "TUBA1A", "INA", "GAP43", "RTN1"]
    },
    "Stress_HeatShock": {
        g: 1.0 for g in ["HSPA1A", "HSPA1B", "HSP90AA1", "HSP90AB1", "HSPB1", "DNAJB1", "BAG3", "FOS", "JUN", "EGR1"]
    },
}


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
        str(PY_EXE),
        r"D:\physwave_paper\scripts\run_real_cohort.py",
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
    """Evaluate signed pathway spatial fields across the 6 AD/control slides using physwave.pathways."""
    slide_files = sorted(READY_DIR.glob("GSE220442_*.h5ad"))
    section_results = []
    wavelengths = [250.0, 600.0, 1400.0]

    for p in slide_files:
        a = ad.read_h5ad(p)
        xy = np.asarray(a.obsm["spatial"], dtype=float)
        ij = a.obs[["array_row", "array_col"]].to_numpy(int)
        lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(ij)}
        pairs = [(i, lookup[k]) for (r, c), i in lookup.items()
                 for k in ((r, c + 2), (r + 1, c + 1), (r + 1, c - 1)) if k in lookup]
        edges = np.asarray(pairs, dtype=int).reshape(-1, 2)
        dists = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
        pitch = float(np.median(dists))
        mesh = pw.finite_volume_mesh(
            xy,
            np.full(len(xy), np.sqrt(3) * pitch ** 2 / 2.0),
            edges,
            (pitch / np.sqrt(3)) / dists,
            pitch=pitch,
        )
        X = sparse.csr_matrix(a.layers["counts"], dtype=float)
        lib = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
        exposure = lib / 10000.0
        rate = X.multiply((1.0 / exposure)[:, None]).toarray()

        # Construct signed pathway field matrix (n_spots x n_pathways)
        gene_to_idx = {g: i for i, g in enumerate(a.var_names)}
        pw_names = list(AD_PATHWAYS.keys())
        pw_mat = np.zeros((a.n_obs, len(pw_names)), dtype=float)
        pw_coverage = {}
        for j, pname in enumerate(pw_names):
            weights = AD_PATHWAYS[pname]
            present = [(gene_to_idx[g], w) for g, w in weights.items() if g in gene_to_idx]
            pw_coverage[pname] = len(present)
            if present:
                w_norm = sum(abs(w) for _, w in present)
                for idx_g, w in present:
                    pw_mat[:, j] += (w / w_norm) * rate[:, idx_g]

        # Build one-hot layer composition matrix
        layers = a.obs["layer_clean"].astype(str).to_numpy()
        uniq = sorted(set(layers))
        C = np.column_stack([(layers == u).astype(float) for u in uniq])
        collar = a.obs["gm_wm_collar"].to_numpy(bool)
        interior = a.obs["gm_wm_interior"].to_numpy(bool)

        res = pw.analyze_section(
            pw_mat,
            mesh,
            wavelengths,
            composition=C,
            feature_names=pw_names,
            boundary_mask=collar,
            interior_mask=interior,
            nugget_power=2,
            trace_mode="auto",
            probes=96,
            seed=20261124,
            patient_id=str(a.obs["patient_id"].iloc[0]),
            section_id=str(a.obs["section_id"].iloc[0]),
            group=1 if str(a.obs["condition"].iloc[0]) == "AD" else 0,
        )
        section_results.append(res)

    cohort_debiased = pw.analyze_cohort(
        section_results,
        endpoint="debiased",
        fine_wavelengths=[250.0],
        coarse_wavelengths=[1400.0],
        seed=20261124,
    )
    cohort_boundary = pw.analyze_cohort(
        section_results,
        endpoint="boundary_debiased",
        seed=20261124,
    )

    def _to_jsonable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, dict):
            return {str(k): _to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_jsonable(x) for x in obj]
        if hasattr(obj, "__dict__"):
            return _to_jsonable(vars(obj))
        return obj

    payload = {
        "cohort": "GSE220442_AD_MTG_Visium",
        "wavelengths_um": wavelengths,
        "pathway_gene_counts": pw_coverage,
        "debiased": _to_jsonable(cohort_debiased),
        "boundary_debiased": _to_jsonable(cohort_boundary),
    }
    PATHWAY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("PATHWAY_JSON_SAVED:", PATHWAY_JSON)


def main() -> None:
    prepare_filtered_cohort(top_n_genes=2500)
    run_cli_cohort()
    run_pathway_analysis()


if __name__ == "__main__":
    main()
