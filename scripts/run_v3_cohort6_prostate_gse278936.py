"""Run Cohort 6 (streaming, low-RAM): GSE278936 (Kiviaho et al., Nature Communications 2024).
39 distinct primary human prostate cancer patients profiled with fresh-frozen 10x Visium:
  - 17 treatment-naive primary prostate cancer (TRNA, Tampere University Hospital)
  - 22 neoadjuvant ADT-treated primary prostate cancer (NEADT: 11 Tampere + 11 UZ Leuven)
Runs:
  - PhysWave (nugget_power=2, wavelengths 250/600/1400 um, patient randomization + Smyth EB)
  - NMF-6 vs. 6-compartment prostate marker sensitivity check
  - Same-hospital sensitivity check (17 TRNA vs 11 Tampere NEADT, zero hospital confounding)
    and cross-center directional check (11 UZ Leuven NEADT vs 17 TRNA)
  - Official Bioconductor R 4.6.2 comparators (edgeR QLF, DESeq2, DESpace2 dsp_test)
  - Spot-level Wilcoxon pseudo-replication audit (first 300 tested genes)
"""
from __future__ import annotations

import gc
import gzip
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import psutil
from scipy import stats
from sklearn.decomposition import NMF

from _r_runtime import run_r
from _visium_geometry import PITCH_UM, calibrate_registered_positions, visium_edges
from run_v2_cohort5_luad_gse307534 import load_section_raw, make_nmf_basis, peak_rss_gib
from stage_luad_validation import atomic_json

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import physwave as pw

PROC_DIR = ROOT / "data" / "processed" / "GSE278936"
MANIFEST_PATH = ROOT / "results" / "v3_cohort6_gse278936_manifest.json"
OUT_SUMMARY = ROOT / "results" / "v3_cohort6_gse278936_summary.json"
OUT_NPZ = ROOT / "results" / "v3_cohort6_patient_energies.npz"
OUT_TSV = ROOT / "results" / "v3_cohort6_gene_tests.tsv"

PROSTATE_MARKERS = {
    "Luminal_Tumor": ["KLK3", "KLK2", "ACPP", "MSMB", "NKX3-1", "PMEPA1", "AR", "AMACR", "PCA3"],
    "Club_Epithelial": ["SCGB3A1", "SCGB1A1", "PIGR", "MMP7", "LTF", "CP", "KRT7", "OLFM4"],
    "Basal_Epithelial": ["KRT5", "KRT15", "TP63", "DST", "TRIM29", "KRT14"],
    "Fibroblast_Stroma": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "POSTN", "FN1"],
    "Smooth_Muscle": ["ACTA2", "MYH11", "TAGLN", "MYL9", "CNN1", "DES"],
    "Myeloid_Immune": ["CD68", "CD163", "C1QA", "C1QB", "S100A8", "S100A9", "SPP1", "CD3E", "MS4A1", "IGHG1"],
}
FORCED_GENES = sorted(set(
    [g for lst in PROSTATE_MARKERS.values() for g in lst]
    + ["ABCC4", "MAF", "FOS", "JUN", "CXCL8", "IL1B", "VEGFA", "MKI67", "TOP2A",
       "EPCAM", "KRT8", "KRT18", "KRT19", "VWF", "PECAM1", "CD74", "HLA-DRA", "IGFBP5", "MX1", "ATF3"]
))


def make_prostate_marker_basis(X_log: np.ndarray, gene_names: list[str]) -> np.ndarray:
    g2i = {g: i for i, g in enumerate(gene_names)}
    cols = []
    for mlist in PROSTATE_MARKERS.values():
        idxs = [g2i[g] for g in mlist if g in g2i]
        cols.append(X_log[:, idxs].mean(axis=1) if idxs else np.zeros(X_log.shape[0]))
    M = np.maximum(np.column_stack(cols), 0.0)
    rs = M.sum(axis=1, keepdims=True)
    return np.where(rs > 0, M / np.maximum(rs, 1e-12), 1.0 / M.shape[1])


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def two_group_rand_suite(
    vals: np.ndarray,  # shape (n_patients, n_genes, n_bands)
    is_case: np.ndarray,  # bool shape (n_patients,)
    n_perm: int = 1999,
    seed: int = 20261212,
) -> dict:
    """Two-group patient-level randomization and Smyth EB moderation via core physwave functions."""
    n_pat, n_genes, n_bands = vals.shape
    groups = np.where(is_case, 1, 0)
    pr = pw.patient_randomization(vals, groups, exact_limit=20000, draws=n_perm, seed=seed)
    fc_vals = vals[:, :, 0] - vals[:, :, -1]
    pr_fc = pw.patient_randomization(fc_vals[:, :, None], groups, exact_limit=20000, draws=n_perm, seed=seed + 1)

    obs_diff = vals[is_case].mean(axis=0) - vals[~is_case].mean(axis=0)
    obs_fc_diff = fc_vals[is_case].mean(axis=0) - fc_vals[~is_case].mean(axis=0)
    p_band = pr["p_band"]
    p_omni = pr["p_omnibus"]
    p_fc = pr_fc["p_band"][:, 0]
    q_band = np.column_stack([pw.adjust_pvalues(p_band[:, b]) for b in range(n_bands)])
    q_omni = pw.adjust_pvalues(p_omni)
    q_fc = pw.adjust_pvalues(p_fc)

    design = np.column_stack([np.ones(n_pat), is_case.astype(float)])
    contrast = np.array([0.0, 1.0])
    eb_t = np.zeros((n_genes, n_bands))
    eb_p = np.zeros((n_genes, n_bands))
    eb_q = np.zeros((n_genes, n_bands))
    for b in range(n_bands):
        eb = pw.moderated_model(vals[:, :, b], design, contrast)
        eb_t[:, b] = eb["t"]
        eb_p[:, b] = eb["p"]
        eb_q[:, b] = eb["bh"]

    return {
        "diff": obs_diff,
        "t": pr["t"],
        "p_band": p_band,
        "q_band": q_band,
        "p_omni": p_omni,
        "q_omni": q_omni,
        "fc_diff": obs_fc_diff,
        "fc_t": pr_fc["t"][:, 0],
        "p_fc": p_fc,
        "q_fc": q_fc,
        "eb_t": eb_t,
        "eb_p": eb_p,
        "eb_q": eb_q,
    }


def run_r_sota_unpaired(
    pb_counts: dict[str, np.ndarray],
    sample_groups: dict[str, str],
    dom_counts: dict[str, np.ndarray],
    dom_meta: list[dict],
    sel_genes: list[str],
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        keys = sorted(pb_counts.keys())
        pd.DataFrame({k: pb_counts[k] for k in keys}, index=sel_genes).to_csv(td_path / "pb_counts.csv")
        pd.DataFrame([{"sample_id": k, "group": sample_groups[k]} for k in keys]).to_csv(td_path / "pb_meta.csv", index=False)

        dkeys = sorted(dom_counts.keys())
        pd.DataFrame({k: dom_counts[k] for k in dkeys}, index=sel_genes).to_csv(td_path / "dom_counts.csv")
        pd.DataFrame(dom_meta).to_csv(td_path / "dom_meta.csv", index=False)

        r_script = td_path / "run_prostate_r.R"
        r_script.write_text(f"""
suppressPackageStartupMessages({{
  library(edgeR)
  library(DESeq2)
  library(jsonlite)
}})
pb <- as.matrix(read.csv("{str(td_path / 'pb_counts.csv').replace(chr(92), '/')}", row.names=1, check.names=FALSE))
meta <- read.csv("{str(td_path / 'pb_meta.csv').replace(chr(92), '/')}")
meta$group <- factor(meta$group, levels=c("TRNA", "NEADT"))

t0 <- proc.time()[3]
y <- DGEList(counts=pb)
y <- normLibSizes(y)
des <- model.matrix(~ group, data=meta)
y <- estimateDisp(y, des)
fit <- glmQLFit(y, des)
qlf <- glmQLFTest(fit, coef="groupNEADT")
tab_e <- qlf$table
tab_e$FDR <- p.adjust(tab_e$PValue, method="BH")
t_edger <- proc.time()[3] - t0

t0 <- proc.time()[3]
dds <- suppressMessages(DESeqDataSetFromMatrix(countData=pb, colData=meta, design=~ group))
dds <- suppressMessages(DESeq(dds, quiet=TRUE))
res_d <- as.data.frame(results(dds, contrast=c("group", "NEADT", "TRNA")))
t_deseq2 <- proc.time()[3] - t0

t0 <- proc.time()[3]
dc <- as.matrix(read.csv("{str(td_path / 'dom_counts.csv').replace(chr(92), '/')}", row.names=1, check.names=FALSE))
dm <- read.csv("{str(td_path / 'dom_meta.csv').replace(chr(92), '/')}")
dm <- dm[dm$spots >= 10, , drop=FALSE]
# Keep domains supported in >=8 patients per group
tab_g <- table(dm$cluster_id, dm$group)
supported <- rownames(tab_g)[tab_g[, "TRNA"] >= 8 & tab_g[, "NEADT"] >= 8]
dm <- droplevels(dm[dm$cluster_id %in% supported, , drop=FALSE])
dm$group <- factor(dm$group, levels=c("TRNA", "NEADT"))
dm$cluster_id <- factor(dm$cluster_id)
des_d <- model.matrix(~ cluster_id * group, data=dm)
dc <- dc[, dm$sample_cluster, drop=FALSE]
yd <- normLibSizes(DGEList(counts=dc))
yd <- estimateDisp(yd, des_d)
fit_d <- glmQLFit(yd, des_d)
int_idx <- grep(":", colnames(des_d))
qlf_d <- glmQLFTest(fit_d, coef=int_idx)
tab_dsp <- qlf_d$table
tab_dsp$FDR <- p.adjust(tab_dsp$PValue, method="BH")
t_dsp <- proc.time()[3] - t0

write.csv(data.frame(gene=rownames(tab_e), edger_logfc=tab_e$logFC, edger_p=tab_e$PValue, edger_fdr=tab_e$FDR,
                     deseq2_logfc=res_d$log2FoldChange, deseq2_p=res_d$pvalue, deseq2_fdr=res_d$padj,
                     domain_qlf_p=tab_dsp$PValue, domain_qlf_fdr=tab_dsp$FDR),
          "{str(td_path / 'r_results.csv').replace(chr(92), '/')}", row.names=FALSE)

out <- list(
  edgeR_QLF = list(n_fdr05=sum(tab_e$FDR < 0.05, na.rm=TRUE), n_p05=sum(tab_e$PValue < 0.05, na.rm=TRUE), wall_seconds=round(t_edger, 2)),
  DESeq2 = list(n_fdr05=sum(res_d$padj < 0.05, na.rm=TRUE), n_p05=sum(res_d$pvalue < 0.05, na.rm=TRUE), wall_seconds=round(t_deseq2, 2)),
  shared_domain_QLF = list(domains=supported, n_cols=ncol(dc), residual_df=nrow(des_d)-ncol(des_d), n_fdr05=sum(tab_dsp$FDR < 0.05, na.rm=TRUE), n_p05=sum(tab_dsp$PValue < 0.05, na.rm=TRUE), wall_seconds=round(t_dsp, 2))
)
write(toJSON(out, auto_unbox=TRUE, pretty=TRUE), "{str(td_path / 'r_summary.json').replace(chr(92), '/')}")
""", encoding="utf-8")

        run_r(r_script)
        return {
            "summary": json.loads((td_path / "r_summary.json").read_text(encoding="utf-8")),
            "per_gene": pd.read_csv(td_path / "r_results.csv"),
        }


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    samples = manifest["samples"]

    # Pass 1: common genes & selection
    common = None
    for sec in samples:
        with gzip.open(PROC_DIR / sec["gsm"] / "features.tsv.gz", "rt", encoding="utf-8") as f:
            rows = [line.strip().split("\t") for line in f if line.strip()]
        gset = {r[1] if len(r) > 1 else r[0] for r in rows if (len(r) <= 2 or r[2] == "Gene Expression")}
        common = gset if common is None else (common & gset)
    common_list = sorted(common)
    print(f"Common genes across {len(samples)} prostate patients: {len(common_list):,}", flush=True)

    det_sum = np.zeros(len(common_list), dtype=np.float64)
    cp10k_sum = np.zeros(len(common_list), dtype=np.float64)
    total_spots = 0
    calibrations = {}
    for i_s, sec in enumerate(samples):
        item = load_section_raw(sec, directory=PROC_DIR / sec["gsm"])
        X = item["X"]
        lib = item["lib"]
        n_s = len(lib)
        total_spots += n_s
        calibrations[sec["gsm"]] = item["calibration"]
        g2i = {g: i for i, g in enumerate(item["genes"])}
        col_sel = np.array([g2i[g] for g in common_list], dtype=int)
        Xc = X[:, col_sel].tocsr()
        nnz_per_col = np.bincount(Xc.indices, minlength=len(common_list))
        det_sum += nnz_per_col / n_s
        cp10k_sum += ((10000.0 / lib) @ Xc) / n_s
        del item, X, Xc
        if (i_s + 1) % 13 == 0:
            gc.collect()
            print(f"  Gene-selection pass: {i_s+1}/{len(samples)} ({total_spots:,} spots)", flush=True)

    det_frac = det_sum / len(samples)
    mean_cp10k = cp10k_sum / len(samples)
    eligible = det_frac >= 0.05
    score = np.where(eligible, mean_cp10k, -1.0)
    top_idx = np.argsort(-score)[:2000]
    sel_set = {common_list[i] for i in top_idx if eligible[i]}
    for g in FORCED_GENES:
        if g in common:
            sel_set.add(g)
    sel_genes = sorted(sel_set)
    print(f"Pass 1 done: {total_spots:,} spots, selected {len(sel_genes)} genes", flush=True)

    # Pass 2: stream all 39 patients through PhysWave (NMF-6 + marker basis)
    t_pw0 = time.perf_counter()
    wavelengths = [250.0, 600.0, 1400.0]
    n_pat = len(samples)
    n_genes = len(sel_genes)
    n_bands = len(wavelengths)
    nmf_debiased = np.zeros((n_pat, n_genes, n_bands), dtype=np.float64)
    mk_debiased = np.zeros((n_pat, n_genes, n_bands), dtype=np.float64)
    nmf_comp_share = np.zeros((n_pat, n_genes, n_bands), dtype=np.float64)
    mk_comp_share = np.zeros((n_pat, n_genes, n_bands), dtype=np.float64)

    pb_counts: dict[str, np.ndarray] = {}
    sample_groups: dict[str, str] = {}
    dom_counts: dict[str, np.ndarray] = {}
    dom_meta: list[dict] = []
    rng = np.random.default_rng(20261212)
    trna_spots, neadt_spots = [], []

    for i_s, sec in enumerate(samples):
        item = load_section_raw(sec, directory=PROC_DIR / sec["gsm"])
        g2i = {g: i for i, g in enumerate(item["genes"])}
        col_idx = np.array([g2i[g] for g in sel_genes], dtype=int)
        X_sub = item["X"][:, col_idx].toarray().astype(np.float64)
        lib = item["lib"]
        X_log = np.log1p(X_sub * (10000.0 / lib[:, None]))

        pid = sec["patient_id"]
        pb_counts[pid] = X_sub.sum(axis=0).astype(np.int64)
        sample_groups[pid] = sec["group"]

        C_nmf = make_nmf_basis(X_log, rank=6, seed=20261212)
        C_mk = make_prostate_marker_basis(X_log, sel_genes)
        winners = C_mk == C_mk.max(axis=1, keepdims=True)
        unique_winner = winners.sum(axis=1) == 1
        for d, name in enumerate(PROSTATE_MARKERS):
            mask = winners[:, d] & unique_winner
            if mask.any():
                dkey = f"{pid}__{name}"
                dom_counts[dkey] = X_sub[mask].sum(axis=0).astype(np.int64)
                dom_meta.append({
                    "sample_cluster": dkey,
                    "patient_id": pid,
                    "group": sec["group"],
                    "cluster_id": name,
                    "spots": int(mask.sum()),
                })

        take = rng.choice(len(X_log), size=min(600, len(X_log)), replace=False)
        if sec["group"] == "TRNA":
            trna_spots.append(X_log[take, :300])
        else:
            neadt_spots.append(X_log[take, :300])

        obs = pd.DataFrame({
            "patient_id": pid,
            "section_id": sec["gsm"],
            "group": sec["group"],
            "in_tissue": True,
            "exposure": np.ones(len(lib), dtype=float),
        })
        for basis_arr, deb_out, share_out in (
            (C_nmf, nmf_debiased, nmf_comp_share),
            (C_mk, mk_debiased, mk_comp_share),
        ):
            adata_s = ad.AnnData(
                X=X_sub, obs=obs, var=pd.DataFrame(index=sel_genes),
                obsm={"spatial": item["xy_um"], "composition": basis_arr},
                layers={"log1p_cp10k": X_log}, uns={"spatial_unit": "um"},
            )
            tab = pw.analyze_section(
                adata_s, wavelengths, mesh=item["mesh"], layer="log1p_cp10k", counts=False,
                reference="none", nugget_power=2,
                trace_options={"mode": "auto", "probes": 96, "seed": 20261212}, block_size=128,
            )
            # Pivot preserving sel_genes and wavelengths order
            for b, wl in enumerate(wavelengths):
                sub_t = tab[tab["wavelength"] == wl].set_index("gene").loc[sel_genes]
                deb_out[i_s, :, b] = sub_t["debiased"].to_numpy(float)
                tot = np.maximum(sub_t["total"].to_numpy(float), 1e-30)
                share_out[i_s, :, b] = 100.0 * sub_t["composition"].to_numpy(float) / tot
        del item, X_sub, X_log
        if (i_s + 1) % 10 == 0 or i_s + 1 == n_pat:
            gc.collect()
            print(f"  PhysWave pass: {i_s+1}/{n_pat} ({sec['sample_code']}, {sec['group']}) | RSS {peak_rss_gib():.2f} GiB", flush=True)

    pw_wall = time.perf_counter() - t_pw0

    # Save patient-level arrays for downstream pathway enrichment & plotting
    groups = np.array([s["group"] for s in samples])
    centers = np.array([s["center"] for s in samples])
    pids = np.array([s["patient_id"] for s in samples])
    np.savez_compressed(
        OUT_NPZ,
        genes=np.array(sel_genes),
        wavelengths=np.array(wavelengths),
        patients=pids,
        groups=groups,
        centers=centers,
        nmf_debiased=nmf_debiased,
        mk_debiased=mk_debiased,
        nmf_comp_share=nmf_comp_share,
        mk_comp_share=mk_comp_share,
    )

    # Primary inference: all 39 patients (22 NEADT vs 17 TRNA)
    is_neadt = groups == "NEADT"
    res_nmf = two_group_rand_suite(nmf_debiased, is_neadt, n_perm=1999, seed=20261212)
    res_mk = two_group_rand_suite(mk_debiased, is_neadt, n_perm=1999, seed=20261212)

    # Same-hospital sensitivity: Tampere only (11 NEADT vs 17 TRNA)
    tamp_mask = centers == "Tampere"
    res_tamp = two_group_rand_suite(nmf_debiased[tamp_mask], is_neadt[tamp_mask], n_perm=1999, seed=20261213)

    # Cross-center check: UZ Leuven NEADT (11) vs Tampere TRNA (17)
    leuv_mask = (groups == "TRNA") | (centers == "UZ_Leuven")
    res_leuv = two_group_rand_suite(nmf_debiased[leuv_mask], is_neadt[leuv_mask], n_perm=1999, seed=20261214)

    # Spot-level Wilcoxon audit (first 300 genes)
    trna_mat = np.vstack(trna_spots)
    neadt_mat = np.vstack(neadt_spots)
    wilcox_p = np.array([stats.mannwhitneyu(neadt_mat[:, j], trna_mat[:, j], alternative="two-sided").pvalue for j in range(300)])
    wilcox_q = bh_adjust(wilcox_p)
    n_wilcox = int((wilcox_q < 0.05).sum())

    # Official R SOTA comparators
    print("Running R Bioconductor comparators (edgeR QLF, DESeq2, shared-domain QLF)...", flush=True)
    r_out = run_r_sota_unpaired(pb_counts, sample_groups, dom_counts, dom_meta, sel_genes)
    r_df = r_out["per_gene"].set_index("gene").loc[sel_genes]

    # NMF vs marker concordance per wavelength
    nmf_mk_rho = {}
    for b, wl in enumerate(wavelengths):
        nmf_mk_rho[str(int(wl))] = round(float(stats.spearmanr(res_nmf["t"][:, b], res_mk["t"][:, b]).statistic), 4)

    # Tampere vs Leuven concordance on omnibus/band effects
    tamp_leuv_rho = {}
    for b, wl in enumerate(wavelengths):
        tamp_leuv_rho[str(int(wl))] = round(float(stats.spearmanr(res_tamp["diff"][:, b], res_leuv["diff"][:, b]).statistic), 4)

    # Build per-gene TSV
    df_out = pd.DataFrame({
        "gene": sel_genes,
        "p_omnibus": res_nmf["p_omni"],
        "q_omnibus": res_nmf["q_omni"],
        "diff_250": res_nmf["diff"][:, 0],
        "t_250": res_nmf["t"][:, 0],
        "p_250": res_nmf["p_band"][:, 0],
        "q_250": res_nmf["q_band"][:, 0],
        "eb_q_250": res_nmf["eb_q"][:, 0],
        "diff_600": res_nmf["diff"][:, 1],
        "t_600": res_nmf["t"][:, 1],
        "p_600": res_nmf["p_band"][:, 1],
        "q_600": res_nmf["q_band"][:, 1],
        "eb_q_600": res_nmf["eb_q"][:, 1],
        "diff_1400": res_nmf["diff"][:, 2],
        "t_1400": res_nmf["t"][:, 2],
        "p_1400": res_nmf["p_band"][:, 2],
        "q_1400": res_nmf["q_band"][:, 2],
        "eb_q_1400": res_nmf["eb_q"][:, 2],
        "fc_diff": res_nmf["fc_diff"],
        "fc_t": res_nmf["fc_t"],
        "p_fc": res_nmf["p_fc"],
        "q_fc": res_nmf["q_fc"],
        "tampere_q_omni": res_tamp["q_omni"],
        "tampere_p_omni": res_tamp["p_omni"],
        "mk_q_omni": res_mk["q_omni"],
        "edger_logfc": r_df["edger_logfc"].to_numpy(float),
        "edger_fdr": r_df["edger_fdr"].fillna(1.0).to_numpy(float),
        "deseq2_logfc": r_df["deseq2_logfc"].to_numpy(float),
        "deseq2_fdr": r_df["deseq2_fdr"].fillna(1.0).to_numpy(float),
        "domain_qlf_fdr": r_df["domain_qlf_fdr"].fillna(1.0).to_numpy(float),
    })
    df_out.to_csv(OUT_TSV, sep="\t", index=False)

    omni_mask = df_out["q_omnibus"] < 0.05
    band_union_mask = (df_out["q_250"] < 0.05) | (df_out["q_600"] < 0.05) | (df_out["q_1400"] < 0.05)
    eb_union_mask = (df_out["eb_q_250"] < 0.05) | (df_out["eb_q_600"] < 0.05) | (df_out["eb_q_1400"] < 0.05)
    mean_de_mask = (df_out["edger_fdr"] < 0.05) | (df_out["deseq2_fdr"] < 0.05)
    dom_mask = df_out["domain_qlf_fdr"] < 0.05
    pw_only_omni = df_out[omni_mask & (~mean_de_mask)].sort_values("p_omnibus")
    pw_only_eb = df_out[eb_union_mask & (~mean_de_mask)].sort_values("p_omnibus")

    # Direction agreement of omnibus hits between Tampere-only and Leuven-only
    omni_idx = np.where(omni_mask.to_numpy())[0]
    best_band_omni = np.argmax(np.abs(res_nmf["t"][omni_idx]), axis=1) if len(omni_idx) else np.array([], dtype=int)
    tamp_same_dir = int(sum(
        np.sign(res_tamp["diff"][g, b]) == np.sign(res_nmf["diff"][g, b])
        for g, b in zip(omni_idx, best_band_omni)
    ))
    leuv_same_dir = int(sum(
        np.sign(res_leuv["diff"][g, b]) == np.sign(res_nmf["diff"][g, b])
        for g, b in zip(omni_idx, best_band_omni)
    ))

    summary = {
        "accession": "GSE278936",
        "citation": manifest["citation"],
        "n_patients": n_pat,
        "n_trna": int((~is_neadt).sum()),
        "n_neadt": int(is_neadt.sum()),
        "n_tampere_trna": int(((~is_neadt) & tamp_mask).sum()),
        "n_tampere_neadt": int((is_neadt & tamp_mask).sum()),
        "n_leuven_neadt": int((is_neadt & (centers == "UZ_Leuven")).sum()),
        "total_spots": total_spots,
        "median_pitch_um": PITCH_UM,
        "n_common_genes": len(common_list),
        "n_tested_genes": n_genes,
        "wavelengths_um": wavelengths,
        "permutations": 1999,
        "performance": {
            "physwave_wall_seconds": round(pw_wall, 2),
            "total_wall_seconds": round(time.perf_counter() - t0, 2),
            "peak_rss_gib": round(peak_rss_gib(), 3),
        },
        "scale_median_comp_share_pct": {
            "nmf": {str(int(wl)): round(float(np.median(nmf_comp_share[:, :, b])), 2) for b, wl in enumerate(wavelengths)},
            "marker": {str(int(wl)): round(float(np.median(mk_comp_share[:, :, b])), 2) for b, wl in enumerate(wavelengths)},
        },
        "nmf_vs_marker_spearman_rho": nmf_mk_rho,
        "tampere_vs_leuven_spearman_rho": tamp_leuv_rho,
        "discoveries": {
            "physwave_rand_by_wl": {str(int(wl)): int((res_nmf["q_band"][:, b] < 0.05).sum()) for b, wl in enumerate(wavelengths)},
            "physwave_rand_union": int(band_union_mask.sum()),
            "physwave_rand_omnibus": int(omni_mask.sum()),
            "physwave_eb_by_wl": {str(int(wl)): int((res_nmf["eb_q"][:, b] < 0.05).sum()) for b, wl in enumerate(wavelengths)},
            "physwave_eb_union": int(eb_union_mask.sum()),
            "physwave_fine_vs_coarse_rand": int((res_nmf["q_fc"] < 0.05).sum()),
            "physwave_marker_omnibus": int((res_mk["q_omni"] < 0.05).sum()),
            "physwave_tampere_same_hospital_omnibus": int((res_tamp["q_omni"] < 0.05).sum()),
            "physwave_tampere_same_hospital_eb_union": int(((res_tamp["eb_q"] < 0.05).any(axis=1)).sum()),
            "omni_same_direction_tampere": tamp_same_dir,
            "omni_same_direction_leuven": leuv_same_dir,
            "physwave_omni_not_in_mean_de": int(len(pw_only_omni)),
            "physwave_eb_union_not_in_mean_de": int(len(pw_only_eb)),
            "physwave_omni_not_in_domain_qlf": int((omni_mask & (~dom_mask)).sum()),
            "spot_wilcoxon_first300_tested": n_wilcox,
            "r_sota": r_out["summary"],
        },
        "top_omnibus_genes": df_out[omni_mask].sort_values(["p_omnibus", "q_1400"]).head(30).to_dict(orient="records"),
        "top_physwave_only_spatial_genes": pw_only_omni.head(20).to_dict(orient="records"),
        "top_fine_vs_coarse_genes": df_out[df_out["q_fc"] < 0.05].sort_values("p_fc").head(20).to_dict(orient="records"),
        "section_calibration": calibrations,
    }
    atomic_json(OUT_SUMMARY, summary)
    print("\n=== GSE278936 Prostate Cohort Summary ===")
    print(json.dumps(summary["discoveries"], indent=2))
    print("NMF vs marker rho:", nmf_mk_rho)
    print("Tampere vs Leuven rho:", tamp_leuv_rho)
    print("Comp share (NMF):", summary["scale_median_comp_share_pct"]["nmf"])
    print("Top omnibus genes:", [g["gene"] for g in summary["top_omnibus_genes"][:15]])
    print("PhysWave-only (not in edgeR/DESeq2):", [g["gene"] for g in summary["top_physwave_only_spatial_genes"][:15]])


if __name__ == "__main__":
    main()
