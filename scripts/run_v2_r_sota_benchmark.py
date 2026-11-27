"""Export real cohorts & matched NB simulations to R Bioconductor SOTA comparators
(DESpace 2.4.1 [DESpace2], DESeq2 1.52.0, edgeR 4.10.7, nnSVG 1.16.1), run Rscript,
and summarize head-to-head metrics against PhysWave (HF-nugget p=2).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import sparse
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import physwave as pw
import run_sim_benchmark as rsb

RSCRIPT = Path(r"D:\R\R-4.6.2\bin\x64\Rscript.exe")
R_HELPER = ROOT / "scripts" / "run_v2_r_sota_baselines.R"
TMP_DIR = ROOT / "data" / "derived" / "v2_r_bench_tmp"
OUT_JSON = ROOT / "results" / "v2_r_sota_benchmark.json"


def _write_sparse_export(out_dir: Path, counts_g_by_s: sparse.spmatrix, genes: list[str], obs_df: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sio.mmwrite(str(out_dir / "counts.mtx"), sparse.coo_matrix(counts_g_by_s))
    (out_dir / "genes.tsv").write_text("\n".join(genes) + "\n", encoding="utf-8")
    (out_dir / "spots.tsv").write_text("\n".join(obs_df["spot_id"].astype(str).tolist()) + "\n", encoding="utf-8")
    obs_df.to_csv(out_dir / "obs.csv", index=False)


def export_ad_visium() -> dict:
    ad_pw = json.loads((ROOT / "results" / "ad_gse220442_physwave.json").read_text(encoding="utf-8"))
    pw_genes = sorted({r["gene"] for r in ad_pw["methods"]["nugget_p2"]["energy"]["bands"]})

    ready_dir = ROOT / "data" / "derived" / "GSE220442_ready"
    h5ads = sorted(ready_dir.glob("GSE220442_*.h5ad"))

    blocks = []
    obs_rows = []
    pb_cols = {}
    pb_meta = []

    first_sec_for_nnsvg = None

    for p in h5ads:
        a = ad.read_h5ad(p)
        sid = str(a.obs["section_id"].iloc[0])
        pid = str(a.obs["patient_id"].iloc[0])
        cond = str(a.obs["condition"].iloc[0])
        sub = a[:, pw_genes]
        X = sparse.csc_matrix(sub.layers["counts"], dtype=np.float64)
        # genes x spots
        G = X.T.tocsc()
        blocks.append(G)

        xy = np.asarray(sub.obsm["spatial"], dtype=np.float64)
        layers = sub.obs["layer"].astype(str).to_numpy()
        spot_ids = [f"{sid}__{i}" for i in range(sub.n_obs)]
        obs_rows.append(pd.DataFrame({
            "spot_id": spot_ids,
            "sample_id": pid,
            "condition": cond,
            "cluster_id": layers,
            "x": xy[:, 0],
            "y": xy[:, 1],
        }))

        pb_cols[pid] = np.asarray(X.sum(axis=0)).ravel()
        pb_meta.append({"sample_id": pid, "condition": cond})

        if first_sec_for_nnsvg is None:
            # Select top 50 HVGs by variance of log1p(CP10K) for single-thread nnSVG timing benchmark
            lib = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
            norm = X.multiply(1e4 / lib[:, None]).tocsr()
            norm.data = np.log1p(norm.data)
            mean_g = np.asarray(norm.mean(axis=0)).ravel()
            sq = norm.copy()
            sq.data **= 2
            var_g = np.asarray(sq.mean(axis=0)).ravel() - mean_g ** 2
            top50 = np.argsort(var_g)[::-1][:50]
            top50_genes = [pw_genes[i] for i in top50]
            first_sec_for_nnsvg = (G[top50, :], top50_genes, obs_rows[-1].copy())

    full_G = sparse.hstack(blocks, format="csc")
    full_obs = pd.concat(obs_rows, ignore_index=True)
    _write_sparse_export(TMP_DIR / "ad_visium_despace", full_G, pw_genes, full_obs)

    # Export nnSVG 50-HVG single section
    nnsvg_G, nnsvg_genes, nnsvg_obs = first_sec_for_nnsvg
    _write_sparse_export(TMP_DIR / "ad_nnsvg_sec", nnsvg_G, nnsvg_genes, nnsvg_obs)

    # Export pseudobulk CSV
    pb_df = pd.DataFrame(pb_cols, index=pw_genes)
    pb_df.index.name = "gene"
    pb_df.reset_index().to_csv(TMP_DIR / "ad_pb_counts.csv", index=False)
    pd.DataFrame(pb_meta).to_csv(TMP_DIR / "ad_pb_meta.csv", index=False)
    return {"n_genes": len(pw_genes), "n_spots": int(full_G.shape[1]), "n_samples": len(pb_meta)}


def export_stereoseq_pb() -> dict:
    st_pw = json.loads((ROOT / "results" / "stereoseq_stds0000056_physwave.json").read_text(encoding="utf-8"))
    st_genes = sorted({r["gene"] for r in st_pw["primary"]["energy"]["bands"]})
    proc_dir = ROOT / "data" / "processed" / "STDS0000056"
    h5ads = sorted(p for p in proc_dir.glob("*.h5ad") if not p.name.endswith("_cohort.h5ad"))

    pb_cols = {}
    pb_meta = []
    for p in h5ads:
        a = ad.read_h5ad(p)
        pid = str(a.obs["patient_id"].iloc[0])
        cond = str(a.obs["condition"].iloc[0])
        sub = a[:, st_genes]
        X = sparse.csc_matrix(sub.layers["counts"], dtype=np.float64)
        pb_cols[pid] = np.asarray(X.sum(axis=0)).ravel()
        pb_meta.append({"sample_id": pid, "condition": cond})

    pb_df = pd.DataFrame(pb_cols, index=st_genes)
    pb_df.index.name = "gene"
    pb_df.reset_index().to_csv(TMP_DIR / "st_pb_counts.csv", index=False)
    pd.DataFrame(pb_meta).to_csv(TMP_DIR / "st_pb_meta.csv", index=False)
    return {"n_genes": len(st_genes), "n_samples": len(pb_meta)}


def export_matched_nb_sims(n_cohorts: int = 25) -> dict:
    """Export matched 10v10 NB cohorts (exact same RNG streams as Phase 2 / HF-nugget ablation)
    across 4 key scenarios: strict_null, pure_mean_shift (eff=1.25), micro_scale_aggregation (eff=0.5),
    and macro_to_boundary_redistribution (eff=0.5).
    Each section has 4 spatial quadrant domains (Q0..Q3) representing cross-sample matched domains for DESpace2.
    """
    sim_root = TMP_DIR / "sim_despace"
    sim_root.mkdir(parents=True, exist_ok=True)

    mesh, _, _, _, _, _ = rsb.geometry()
    xs, ys = mesh.coordinates.T
    mid_x, mid_y = float(np.median(xs)), float(np.median(ys))
    quads = np.array([
        f"Q{int(x >= mid_x) * 2 + int(y >= mid_y)}"
        for x, y in zip(xs, ys)
    ])

    scenarios_spec = [
        ("strict_null", 1, -1, 0.0),
        ("pure_mean_shift_1.25", 2, 0, 1.25),
        ("micro_scale_aggregation_0.5", 2, 2, 0.5),
        ("macro_to_boundary_0.5", 2, 3, 0.5),
    ]
    manifest = {}
    affected = [f"g{i:02d}" for i in range(rsb.NGENES // 3)]
    all_genes = [f"g{i:02d}" for i in range(rsb.NGENES)]
    eff_idx_map = {0.5: 0, 1.25: 1}
    cond = (np.arange(20) >= 10).astype(int)

    for sc_name, stream_id, sc_idx, eff in scenarios_spec:
        items = []
        for rep in range(n_cohorts):
            if sc_idx < 0:
                field, assay_rng, *_ = rsb.streams(1, 10, rep)
                lat, _, _ = rsb.simulate(field, 10, "strict_null", 0.0)
            else:
                field, assay_rng, *_ = rsb.streams(2, 10, sc_idx, eff_idx_map[eff], rep)
                lat, _, _ = rsb.simulate(field, 10, rsb.SCENARIOS[sc_idx], eff)
            # lat shape: (n_nodes, n_sections, n_genes) -> transpose to (n_sections, n_nodes, n_genes)
            lat_sng = np.transpose(lat, (1, 0, 2))
            rates = np.exp(np.clip(lat_sng, -5.0, 5.0))
            expo = 20.0 * assay_rng.lognormal(0.0, 0.15, size=(lat_sng.shape[0], lat_sng.shape[1], 1))
            mu = rates * expo
            shape = 30.0
            lam = assay_rng.gamma(shape, mu / shape)
            counts = assay_rng.poisson(lam)  # (n_sections, n_nodes, n_genes)

            n_sec, n_nodes, n_genes = counts.shape
            G_mat = counts.reshape(n_sec * n_nodes, n_genes).T  # genes x spots
            obs_list = []
            for s in range(n_sec):
                pid = f"P{s // 2:02d}"
                c_lbl = "case" if cond[s // 2] == 1 else "control"
                for k in range(n_nodes):
                    obs_list.append((f"S{s:02d}_{k:03d}", pid, c_lbl, quads[k], xs[k], ys[k]))
            obs_df = pd.DataFrame(obs_list, columns=["spot_id", "sample_id", "condition", "cluster_id", "x", "y"])
            subdir = f"{sc_name}_rep{rep:03d}"
            _write_sparse_export(sim_root / subdir, sparse.csc_matrix(G_mat, dtype=np.float64), all_genes, obs_df)
            items.append({"cohort_idx": rep, "subdir": subdir, "affected_genes": affected})
        manifest[sc_name] = items

    (sim_root / "sim_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"n_cohorts_per_scenario": n_cohorts, "scenarios": [s[0] for s in scenarios_spec]}


def summarize_and_compare(r_raw: dict) -> dict:
    # 1. Compare AD PhysWave vs real DESpace2, DESeq2, edgeR
    ad_pw = json.loads((ROOT / "results" / "ad_gse220442_physwave.json").read_text(encoding="utf-8"))
    bands = pd.DataFrame(ad_pw["methods"]["nugget_p2"]["energy"]["bands"])
    best_pw = bands.sort_values("eb_p").drop_duplicates("gene").set_index("gene")

    def _corr_with_pw(genes_list, pvals_list):
        df = pd.DataFrame({"gene": genes_list, "p": pvals_list}).dropna().set_index("gene")
        common = best_pw.index.intersection(df.index)
        rho, p = spearmanr(
            -np.log10(np.clip(best_pw.loc[common, "eb_p"].to_numpy(float), 1e-12, 1.0)),
            -np.log10(np.clip(df.loc[common, "p"].to_numpy(float), 1e-12, 1.0)),
        )
        return {"n_common": int(len(common)), "spearman_rho": float(rho), "spearman_p": float(p)}

    ad_r = r_raw["ad_gse220442"]
    ad_summary = {
        "edgeR_QLF": {
            "version": ad_r["pseudobulk"]["edgeR_QLF"]["version"],
            "n_genes": ad_r["pseudobulk"]["n_genes"],
            "n_fdr05": ad_r["pseudobulk"]["edgeR_QLF"]["n_fdr05"],
            "n_p05": ad_r["pseudobulk"]["edgeR_QLF"]["n_p05"],
            "wall_seconds": ad_r["pseudobulk"]["edgeR_QLF"]["wall_seconds"],
            "vs_physwave": _corr_with_pw(ad_r["pseudobulk"]["edgeR_QLF"]["genes"], ad_r["pseudobulk"]["edgeR_QLF"]["pvalue"]),
        },
        "DESeq2": {
            "version": ad_r["pseudobulk"]["DESeq2"]["version"],
            "n_genes": ad_r["pseudobulk"]["n_genes"],
            "n_fdr05": ad_r["pseudobulk"]["DESeq2"]["n_fdr05"],
            "n_p05": ad_r["pseudobulk"]["DESeq2"]["n_p05"],
            "wall_seconds": ad_r["pseudobulk"]["DESeq2"]["wall_seconds"],
            "vs_physwave": _corr_with_pw(ad_r["pseudobulk"]["DESeq2"]["genes"], ad_r["pseudobulk"]["DESeq2"]["pvalue"]),
        },
        "DESpace2_dsp_test": {
            "version": ad_r["despace2"]["version"],
            "n_tested_genes": ad_r["despace2"]["n_tested_genes"],
            "n_fdr05": ad_r["despace2"]["n_fdr05"],
            "n_p05": ad_r["despace2"]["n_p05"],
            "wall_seconds": ad_r["despace2"]["wall_seconds"],
            "vs_physwave": _corr_with_pw(ad_r["despace2"]["genes"], ad_r["despace2"]["pvalue"]),
        },
        "nnSVG_single_section": ad_r["nnsvg_single_section"],
    }

    st_r = r_raw["stereoseq_stds0000056"]["pseudobulk"]
    st_summary = {
        "edgeR_QLF": {
            "version": st_r["edgeR_QLF"]["version"],
            "n_genes": st_r["n_genes"],
            "n_fdr05": st_r["edgeR_QLF"]["n_fdr05"],
            "n_p05": st_r["edgeR_QLF"]["n_p05"],
            "wall_seconds": st_r["edgeR_QLF"]["wall_seconds"],
        },
        "DESeq2": {
            "version": st_r["DESeq2"]["version"],
            "n_genes": st_r["n_genes"],
            "n_fdr05": st_r["DESeq2"]["n_fdr05"],
            "n_p05": st_r["DESeq2"]["n_p05"],
            "wall_seconds": st_r["DESeq2"]["wall_seconds"],
        },
    }

    # 2. Summarize DESpace2 simulation metrics
    sim_summary = {}
    for sc_name, rows in r_raw["sim_despace2"].items():
        nom_rates = []
        bh_tprs = []
        bh_fdrs = []
        walls = []
        n_ok = 0
        for row in rows:
            if "error" in row:
                continue
            n_ok += 1
            walls.append(float(row["wall_seconds"]))
            genes = row["genes"]
            pvals = np.array([np.nan if v is None else float(v) for v in row["pvalue"]])
            fdrs = np.array([np.nan if v is None else float(v) for v in row["fdr"]])
            aff = set(row["affected_genes"])
            is_aff = np.array([g in aff for g in genes])
            if sc_name == "strict_null":
                nom_rates.append(float(np.nanmean(pvals <= 0.05)))
                bh_tprs.append(float(np.nanmean(fdrs <= 0.05)))
            else:
                nom_rates.append(float(np.nanmean(pvals[is_aff] <= 0.05)))
                bh_tprs.append(float(np.nanmean(fdrs[is_aff] <= 0.05)))
                called = np.isfinite(fdrs) & (fdrs <= 0.05)
                r_cnt = int(called.sum())
                v_cnt = int((called & (~is_aff)).sum())
                bh_fdrs.append(v_cnt / max(r_cnt, 1))
        sim_summary[sc_name] = {
            "n_cohorts_ok": n_ok,
            "nominal_call_rate_p05": float(np.mean(nom_rates)) if nom_rates else None,
            "bh_tpr_fdr05": float(np.mean(bh_tprs)) if bh_tprs else None,
            "actual_bh_fdr": float(np.mean(bh_fdrs)) if bh_fdrs else None,
            "mean_wall_seconds": float(np.mean(walls)) if walls else None,
        }

    return {
        "r_version": r_raw["r_version"],
        "bioconductor_version": r_raw["bioconductor_version"],
        "packages": r_raw["packages"],
        "ad_gse220442": ad_summary,
        "stereoseq_stds0000056": st_summary,
        "sim_despace2_10v10_nb": sim_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print("[PY] Exporting AD Visium & Stereo-seq counts...", flush=True)
    ad_meta = export_ad_visium()
    st_meta = export_stereoseq_pb()
    print("[PY] Exporting matched 10v10 NB simulation cohorts (25/scenario)...", flush=True)
    sim_meta = export_matched_nb_sims(n_cohorts=25)

    r_raw_json = TMP_DIR / "r_sota_raw.json"
    print("[PY] Invoking Rscript:", RSCRIPT, flush=True)
    proc = subprocess.run(
        [str(RSCRIPT), str(R_HELPER), str(TMP_DIR), str(r_raw_json)],
        capture_output=True, text=True, check=False,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print("STDERR:", proc.stderr)
        raise RuntimeError(f"Rscript failed with exit code {proc.returncode}")

    r_raw = json.loads(r_raw_json.read_text(encoding="utf-8"))
    summary = summarize_and_compare(r_raw)
    summary["export_meta"] = {"ad": ad_meta, "stereoseq": st_meta, "sim": sim_meta}
    summary["total_wall_seconds"] = round(time.perf_counter() - t0, 2)

    OUT_JSON.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[PY] SAVED STRICT JSON:", OUT_JSON)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
