"""Benchmark installed Bioconductor methods on the real AD, regeneration and TNBC cohorts."""
from __future__ import annotations

import hashlib
import json
import tempfile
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
from _r_runtime import run_r
from run_real_cohort import visium_edges
from threadpoolctl import threadpool_limits

R_HELPER = ROOT / "scripts" / "run_v2_r_sota_baselines.R"
OUT_JSON = ROOT / "results" / "v2_r_sota_benchmark.json"


def _write_sparse_export(out_dir: Path, counts_g_by_s: sparse.spmatrix, genes: list[str], obs_df: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sio.mmwrite(str(out_dir / "counts.mtx"), sparse.coo_matrix(counts_g_by_s))
    (out_dir / "genes.tsv").write_text("\n".join(genes) + "\n", encoding="utf-8")
    (out_dir / "spots.tsv").write_text("\n".join(obs_df["spot_id"].astype(str).tolist()) + "\n", encoding="utf-8")
    obs_df.to_csv(out_dir / "obs.csv", index=False)


def export_ad_visium(tmp_dir) -> dict:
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

        if sid == "GSE220442_1_1":
            # The ready H5AD has only the 2,512 selected genes. Its site totals
            # were recorded on the original count matrix before that selection.
            lib = a.obs["total_counts"].to_numpy(dtype=float)
            selected_total = np.asarray(X.sum(axis=1)).ravel()
            if not np.isfinite(lib).all() or np.any((lib <= 0) | (lib < selected_total)):
                raise ValueError("Invalid original full-library totals in timing section")
            norm = X.multiply(1e4 / lib[:, None]).tocsr()
            norm.data = np.log1p(norm.data)
            var_g = np.asarray(norm.power(2).mean(axis=0)).ravel() - np.asarray(norm.mean(axis=0)).ravel()**2
            top = np.argsort(-var_g, kind="stable")[:50]
            meta = obs_rows[-1].copy()
            meta["array_row"] = sub.obs["array_row"].to_numpy(int)
            meta["array_col"] = sub.obs["array_col"].to_numpy(int)
            first_sec_for_nnsvg = (norm[:, top].T, [pw_genes[i] for i in top], meta)
    if first_sec_for_nnsvg is None:
        raise ValueError("Missing prespecified timing section GSE220442_1_1")

    full_G = sparse.hstack(blocks, format="csc")
    full_obs = pd.concat(obs_rows, ignore_index=True)
    _write_sparse_export(tmp_dir / "ad_visium_despace", full_G, pw_genes, full_obs)

    # One identical full-library normalized input for both single-section timings.
    nnsvg_G, nnsvg_genes, nnsvg_obs = first_sec_for_nnsvg
    _write_sparse_export(tmp_dir / "ad_nnsvg_sec", nnsvg_G, nnsvg_genes, nnsvg_obs)

    # Export pseudobulk CSV
    pb_df = pd.DataFrame(pb_cols, index=pw_genes)
    pb_df.index.name = "gene"
    pb_df.reset_index().to_csv(tmp_dir / "ad_pb_counts.csv", index=False)
    pd.DataFrame(pb_meta).to_csv(tmp_dir / "ad_pb_meta.csv", index=False)
    return {"n_genes": len(pw_genes), "n_spots": int(full_G.shape[1]), "n_samples": len(pb_meta)}


def export_stereoseq_pb(tmp_dir) -> dict:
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
    pb_df.reset_index().to_csv(tmp_dir / "st_pb_counts.csv", index=False)
    pd.DataFrame(pb_meta).to_csv(tmp_dir / "st_pb_meta.csv", index=False)
    return {"n_genes": len(st_genes), "n_samples": len(pb_meta)}


def time_physwave(directory):
    # Both timers exclude common input reading, log normalization and feature selection.
    obs = pd.read_csv(directory / "obs.csv")
    genes = (directory / "genes.tsv").read_text(encoding="utf-8").splitlines()
    field = sio.mmread(directory / "counts.mtx").T.tocsr()
    xy = obs[["x", "y"]].to_numpy()
    obs = obs.set_index("spot_id").assign(patient_id="1_1", section_id="GSE220442_1_1", exposure=1.0)
    a = ad.AnnData(field, obs=obs, var=pd.DataFrame(index=genes),
                   obsm={"spatial": xy, "composition": pd.get_dummies(obs.cluster_id).to_numpy(float)},
                   uns={"spatial_unit":"um"})
    elapsed = []
    with threadpool_limits(limits=1):
        for _ in range(3):
            t0 = time.perf_counter()
            edges = visium_edges(obs)
            distances = np.linalg.norm(xy[edges[:,0]] - xy[edges[:,1]], axis=1)
            pitch = np.median(distances)
            mesh = pw.finite_volume_mesh(xy, np.full(len(xy), np.sqrt(3)*pitch**2/2), edges,
                                         pitch/np.sqrt(3)/distances,pitch=pitch)
            data = pw.analyze_section(a, [250,600,1400], mesh=mesh, counts=False, reference="global",
                                      trace_options={"mode":"auto","probes":96,"seed":20261129})
            elapsed.append(time.perf_counter() - t0)
            if len(data) != 3*len(genes) or not np.isfinite(data["debiased"]).all():
                raise ValueError("Incomplete single-section endpoints")
    digests = {f:hashlib.sha256((directory / f).read_bytes()).hexdigest()
               for f in ("counts.mtx", "genes.tsv", "obs.csv")}
    return dict(wall_seconds=float(np.median(elapsed)), repetitions_seconds=elapsed, input_sha256=digests,
                physical_wavelengths_um=[250,600,1400], genes=genes, n_spots=len(obs),
                section="GSE220442_1_1", scope="One thread, mesh construction and three band endpoints with reference moments")


def export_xenium_pb(tmp_dir):
    root = ROOT / "data/derived"
    counts = pd.read_csv(root / "v2_xenium_full44_pb_counts.csv",index_col="patient_id")
    meta = pd.read_csv(root / "v2_xenium_full44_pb_meta.csv").set_index("patient_id")
    if len(counts) != 44 or set(meta.index) != set(counts.index):
        raise ValueError("Expected all 44 Xenium donors")
    counts.T.rename_axis("gene").to_csv(tmp_dir / "tnbc_counts.csv")
    meta.loc[counts.index, ["sample_id","condition"]].to_csv(tmp_dir / "tnbc_meta.csv",index=False)
    return dict(n_samples=len(counts),n_genes=counts.shape[1])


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

    def compact_pb(table):
        return {"n_samples":table["n_samples"],
                **{k:{**{key:table[k][key] for key in ("version","n_fdr05","n_p05","wall_seconds")},
                      "n_genes":table["n_genes"]} for k in ("edgeR_QLF","DESeq2")}}
    return dict(r_version=r_raw["r_version"], bioconductor_version=r_raw["bioconductor_version"],
                packages=r_raw["packages"], ad_gse220442=ad_summary,
                stereoseq_stds0000056=compact_pb(r_raw["stereoseq_stds0000056"]["pseudobulk"]),
                xenium_gse348499_full44=compact_pb(r_raw["xenium_gse348499_full44"]))


def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="physwave-real-") as tmp:
        directory = Path(tmp)
        ad_meta = export_ad_visium(directory)
        st_meta = export_stereoseq_pb(directory)
        xe_meta = export_xenium_pb(directory)
        pw_time = time_physwave(directory / "ad_nnsvg_sec")
        raw_path = directory / "r_sota_raw.json"
        run_r(R_HELPER, directory, raw_path, single_thread=True)
        summary = summarize_and_compare(json.loads(raw_path.read_text(encoding="utf-8")))
        nn_time = summary["ad_gse220442"]["nnSVG_single_section"]
        for key in ("section", "n_spots", "genes", "input_sha256"):
            if pw_time[key] != nn_time[key]:
                raise ValueError(f"Timing input mismatch: {key}")
        summary["ad_gse220442"]["physwave_single_section"] = pw_time
        summary["ad_gse220442"]["timing_input"] = (
            "50 highest-variance genes in the common 2,512-gene panel, normalized by pre-selection "
            "full-library site totals (log1p CP10K). Identical coordinate rows and normalized values "
            "for both methods. Coordinate and input reading and shared normalization excluded.")
        summary["export_meta"] = {"ad":ad_meta,"stereoseq":st_meta,"xenium_full44":xe_meta}
    summary["total_wall_seconds"] = round(time.perf_counter() - t0, 2)

    OUT_JSON.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[PY] SAVED STRICT JSON:", OUT_JSON)
    print(summary["ad_gse220442"]["nnSVG_single_section"],flush=True)


if __name__ == "__main__":
    main()
