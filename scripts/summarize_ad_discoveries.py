"""Summarize GSE220442 PhysWave EB-moderated discoveries, boundary hits, pathways, and Pseudobulk comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ttest_ind

sys.path.insert(0, str((Path(__file__).resolve().parent.parent / r"src")))
import physwave as pw

RES_PATH = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_physwave.json")
READY_DIR = (Path(__file__).resolve().parent.parent / r"data\derived\GSE220442_ready")
PB_DIR = (Path(__file__).resolve().parent.parent / r"data\derived\baselines_GSE220442")
SUMMARY_OUT = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_summary.json")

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


def inspect_main_json() -> dict:
    d = json.loads(RES_PATH.read_text(encoding="utf-8"))
    nug = d["methods"]["nugget_p2"]
    en = nug["energy"]
    bd = nug["boundary"]

    df_bands = pd.DataFrame(en["bands"])
    df_fvc = pd.DataFrame(en["fine_vs_coarse"])
    df_bd = pd.DataFrame(bd["bands"])

    print("ENERGY BANDS COLS:", list(df_bands.columns), "rows:", len(df_bands))
    pcol = next(c for c in ["eb_p", "moderated_p", "p_eb", "p_moderated", "pvalue", "p_value"] if c in df_bands.columns)
    qcol = next((c for c in ["eb_q_bh", "moderated_q_bh", "q_eb_bh", "eb_bh", "q_bh", "bh", "fdr"] if c in df_bands.columns), None)
    print(f"Using EB p-col={pcol}, q-col={qcol}")

    band_stats = {}
    for wl, sub in df_bands.groupby("wavelength"):
        p05 = int((sub[pcol] < 0.05).sum())
        p01 = int((sub[pcol] < 0.01).sum())
        q10 = int((sub[qcol] < 0.10).sum()) if qcol else 0
        q05 = int((sub[qcol] < 0.05).sum()) if qcol else 0
        band_stats[str(wl)] = {"p_lt_005": p05, "p_lt_001": p01, "fdr_lt_010": q10, "fdr_lt_005": q05}
        print(f"  wl={wl:6.1f} um: EB p<0.05={p05:4d}, p<0.01={p01:3d}, BH<0.10={q10:3d}, BH<0.05={q05:3d}")

    cols_show = [c for c in ["gene", "wavelength", "estimate", "effect", "eb_t", "t_moderated", pcol, qcol] if c and c in df_bands.columns]
    print("\n--- TOP 25 PHYSWAVE HF-NUGGET (p=2) EB BAND REMODELING GENES ---")
    print(df_bands.sort_values(pcol).head(25)[cols_show].to_string(index=False))

    print("\n--- TOP 15 FINE-VS-COARSE (250 vs 1400 um) SCALE SHIFT GENES ---")
    fvc_p = next(c for c in ["eb_p", "moderated_p", "p_eb", "pvalue", "p_value"] if c in df_fvc.columns)
    fvc_q = next((c for c in ["eb_q_bh", "moderated_q_bh", "q_bh", "bh", "fdr"] if c in df_fvc.columns), None)
    fvc_cols = [c for c in ["gene", "estimate", "effect", "eb_t", "t_moderated", fvc_p, fvc_q] if c and c in df_fvc.columns]
    print(df_fvc.sort_values(fvc_p).head(15)[fvc_cols].to_string(index=False))

    print("\n--- TOP 15 GRAY/WHITE-MATTER BIOLOGICAL BOUNDARY (D_partial) GENES ---")
    bd_p = next(c for c in ["eb_p", "moderated_p", "p_eb", "pvalue", "p_value"] if c in df_bd.columns)
    bd_q = next((c for c in ["eb_q_bh", "moderated_q_bh", "q_bh", "bh", "fdr"] if c in df_bd.columns), None)
    bd_cols = [c for c in ["gene", "wavelength", "estimate", "effect", "eb_t", "t_moderated", bd_p, bd_q] if c and c in df_bd.columns]
    print(df_bd.sort_values(bd_p).head(15)[bd_cols].to_string(index=False))

    # Inspect baseline directory & cross-compare with Pseudobulk Mean DE
    all_pb = list(PB_DIR.rglob("*")) if PB_DIR.exists() else []
    print("\nBaseline files:", [p.name for p in all_pb if p.is_file()])
    pb_df = None
    for pf in all_pb:
        if pf.is_file() and pf.suffix == ".csv" and "pseudobulk" in pf.name.lower():
            pb_df = pd.read_csv(pf)
            print(f"Loaded Pseudobulk: {pf.name} ({len(pb_df)} rows, cols={list(pb_df.columns)})")
            break
    if pb_df is None:
        for pf in all_pb:
            if pf.is_file() and pf.suffix == ".parquet" and "pseudobulk" in pf.name.lower():
                pb_df = pd.read_parquet(pf)
                print(f"Loaded Pseudobulk: {pf.name} ({len(pb_df)} rows, cols={list(pb_df.columns)})")
                break

    mean_invariant = []
    if pb_df is not None:
        gcol = next(c for c in ["gene", "feature", "var_name"] if c in pb_df.columns)
        pb_pcol = next((c for c in ["eb_pvalue", "ebayes_p", "pvalue", "p_value", "p_eb", "p"] if c in pb_df.columns), None)
        pb_qcol = next((c for c in ["eb_fdr", "ebayes_fdr", "fdr", "q_bh", "qvalue", "padj"] if c in pb_df.columns), None)
        if pb_pcol:
            pb_map = pb_df.set_index(gcol)[[pb_pcol] + ([pb_qcol] if pb_qcol else [])].to_dict("index")
            best_pw = df_bands.sort_values(pcol).drop_duplicates("gene")
            for _, row in best_pw[best_pw[pcol] < 0.01].iterrows():
                g = row["gene"]
                info = pb_map.get(g)
                if info and pd.notna(info[pb_pcol]) and float(info[pb_pcol]) > 0.20:
                    eff_col = "estimate" if "estimate" in row else "effect"
                    mean_invariant.append({
                        "gene": g,
                        "wavelength_um": float(row["wavelength"]),
                        "pw_effect": float(row[eff_col]),
                        "pw_eb_p": float(row[pcol]),
                        "pw_eb_fdr": float(row[qcol]) if qcol else None,
                        "pseudobulk_p": float(info[pb_pcol]),
                        "pseudobulk_fdr": float(info[pb_qcol]) if pb_qcol and pd.notna(info[pb_qcol]) else None,
                    })
            print(f"\nMEAN-INVARIANT SPATIALLY REMODELED AD GENES (PhysWave EB p<0.01 & Pseudobulk p>0.20): {len(mean_invariant)}")
            if mean_invariant:
                print(pd.DataFrame(mean_invariant).head(20).to_string(index=False))

    return {
        "n_genes": int(df_bands["gene"].nunique()),
        "band_stats": band_stats,
        "eb_top_30": df_bands.sort_values(pcol).head(30).to_dict("records"),
        "fine_vs_coarse_top_20": df_fvc.sort_values(fvc_p).head(20).to_dict("records"),
        "boundary_top_20": df_bd.sort_values(bd_p).head(20).to_dict("records"),
        "mean_invariant_hits": mean_invariant[:50],
    }


def run_ad_pathways() -> dict:
    slide_files = sorted(READY_DIR.glob("GSE220442_*.h5ad"))
    wavelengths = [250.0, 600.0, 1400.0]
    pw_names = list(AD_PATHWAYS.keys())
    dfs = []
    pw_cov = {}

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

        gene_to_idx = {g: i for i, g in enumerate(a.var_names)}
        pw_mat = np.zeros((a.n_obs, len(pw_names)), dtype=float)
        for j, pname in enumerate(pw_names):
            weights = AD_PATHWAYS[pname]
            present = [(gene_to_idx[g], w) for g, w in weights.items() if g in gene_to_idx]
            pw_cov[pname] = len(present)
            if present:
                w_norm = sum(abs(w) for _, w in present)
                for idx_g, w in present:
                    pw_mat[:, j] += (w / w_norm) * rate[:, idx_g]

        pw_ad = ad.AnnData(
            X=pw_mat,
            obs=a.obs[["patient_id", "section_id", "layer_clean"]].copy(),
            var=pd.DataFrame(index=pw_names),
        )
        pw_ad.obs["cell_type"] = a.obs["layer_clean"].astype(str).to_numpy()
        pw_ad.obs["exposure"] = 1.0
        pw_ad.obs["group"] = 1 if str(a.obs["condition"].iloc[0]) == "AD" else 0
        pw_ad.obsm["spatial"] = xy
        pw_ad.uns["spatial_unit"] = "um"

        df_sec = pw.analyze_section(
            pw_ad,
            wavelengths,
            mesh=mesh,
            counts=False,
            collar=a.obs["gm_wm_collar"].to_numpy(bool),
            interior=a.obs["gm_wm_interior"].to_numpy(bool),
            nugget_power=2,
            trace_options={"mode": "auto", "probes": 96, "seed": 20261124},
        )
        dfs.append(df_sec)

    all_sec = pd.concat(dfs, ignore_index=True)
    pt_df = all_sec.groupby(["patient_id", "group", "gene", "wavelength"], as_index=False)[
        ["debiased", "adjusted", "composition", "total", "boundary_debiased"]
    ].mean()

    pathway_rows = []
    for (pname, wl), sub in pt_df.groupby(["gene", "wavelength"]):
        ad_v = sub[sub["group"] == 1]["debiased"].to_numpy()
        ct_v = sub[sub["group"] == 0]["debiased"].to_numpy()
        ad_b = sub[sub["group"] == 1]["boundary_debiased"].to_numpy()
        ct_b = sub[sub["group"] == 0]["boundary_debiased"].to_numpy()
        comp_share = float(sub["composition"].mean() / max(sub["total"].mean(), 1e-12))
        t_stat, p_val = ttest_ind(ad_v, ct_v, equal_var=True)
        tb_stat, pb_val = ttest_ind(ad_b, ct_b, equal_var=True)
        pathway_rows.append({
            "pathway": pname,
            "n_genes": pw_cov[pname],
            "wavelength_um": float(wl),
            "ad_debiased_mean": float(ad_v.mean()),
            "ctrl_debiased_mean": float(ct_v.mean()),
            "delta_debiased": float(ad_v.mean() - ct_v.mean()),
            "comp_share": comp_share,
            "t_debiased": float(t_stat),
            "p_debiased": float(p_val),
            "delta_boundary": float(ad_b.mean() - ct_b.mean()),
            "p_boundary": float(pb_val),
            "ad_patients": ad_v.tolist(),
            "ctrl_patients": ct_v.tolist(),
        })

    df_pw = pd.DataFrame(pathway_rows).sort_values("p_debiased")
    print("\n--- AD PATHWAY SPATIAL FIELD REMODELING (GSE220442) ---")
    print(df_pw[["pathway", "wavelength_um", "delta_debiased", "comp_share", "p_debiased", "delta_boundary", "p_boundary"]].to_string(index=False))
    return {"coverage": pw_cov, "results": pathway_rows}


def main() -> None:
    main_sum = inspect_main_json()
    pw_sum = run_ad_pathways()
    SUMMARY_OUT.write_text(json.dumps({"genes": main_sum, "pathways": pw_sum}, indent=2), encoding="utf-8")
    print("\nSAVED:", SUMMARY_OUT)


if __name__ == "__main__":
    main()
