"""Run Cohort 5 (streaming, low-RAM): GSE307534 (Peng et al., Cancer Cell 2026).
20 strictly paired patients (45 FFPE Visium CytAssist sections, 503,991 spots): Pre-invasive AAH/AIS vs. Invasive LUAD.
Streams one section at a time so peak RAM stays minimal while running:
  - PhysWave (nugget_power=2, wavelengths 250/600/1400 um, exhaustive paired patient sign flips + paired Smyth EB)
  - NMF-6 vs. 6-compartment canonical lung/TME marker sensitivity check
  - Official Bioconductor R 4.6.2 paired comparators (edgeR QLF, DESeq2, shared-marker domain interaction QLF)
  - Spot-level Wilcoxon pseudo-replication audit (300 alphabetically ordered tested genes)
"""
from __future__ import annotations

import gc
import gzip
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import psutil
from scipy import io as sio, sparse, stats
from scipy.spatial import cKDTree
from sklearn.decomposition import NMF

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import physwave as pw

PROC_DIR = ROOT / "data" / "processed" / "GSE307534"
MANIFEST_PATH = ROOT / "results" / "v2_cohort5_gse307534_manifest.json"
OUT_SUMMARY = ROOT / "results" / "v2_cohort5_gse307534_summary.json"
from _r_runtime import run_r

INFERENCE_NOTES = {
    "p_rand": "Exhaustive two-sided within-patient maximum across the three wavelengths.",
    "q_rand": "BH across the 2,021 gene-level omnibus p-values.",
    "best_wl_um": "Band with the lowest nominal empirical Bayes p-value, for description only.",
    "top_physwave_only_spatial_genes": "Omnibus calls outside both mean-expression discovery lists. "
                                       "These genes were not tested for mean equivalence.",
    "domain_qlf_fdr": "BH for the paired shared-marker domain-by-stage interaction fitted with edgeR.",
    "missing_comparator_values": "A missing comparator p-value or adjusted p-value is serialized as 1.",
}

LUNG_MARKERS = {
    "Alveolar_AT1_AT2": ["SFTPC", "SFTPB", "SFTPA1", "AGER", "HOPX", "SCGB1A1"],
    "Epithelial_Tumor": ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19", "MUC1", "CEACAM5", "CEACAM6"],
    "Fibroblast_CAF": ["COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "FAP", "ACTA2", "TAGLN"],
    "Myeloid_Macrophage": ["CD68", "CD163", "C1QA", "C1QB", "SPP1", "MARCO", "APOE"],
    "Lymphoid_TBPlasma": ["CD3E", "CD8A", "CD4", "MS4A1", "CD79A", "MZB1", "CXCL13"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "EMCN", "KDR"],
}
FORCED_GENES = sorted(set(
    [g for lst in LUNG_MARKERS.values() for g in lst]
    + ["MMP11", "MMP9", "CXCL9", "CXCL10", "MYH11", "MDK", "WNT7B", "KRT17", "MKI67", "TOP2A",
       "IGKC", "IGHG1", "TIMP1", "LUM", "DCN", "S100A2", "KRT5", "NAPSA", "NKX2-1"]
))


def read_10x_mtx(sdir: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    with gzip.open(sdir / "barcodes.tsv.gz", "rt", encoding="utf-8") as f:
        barcodes = np.array([line.strip() for line in f if line.strip()])
    with gzip.open(sdir / "features.tsv.gz", "rt", encoding="utf-8") as f:
        rows = [line.strip().split("\t") for line in f if line.strip()]
    names = np.array([r[1] if len(r) > 1 else r[0] for r in rows])
    ftypes = np.array([r[2] if len(r) > 2 else "Gene Expression" for r in rows])
    with gzip.open(sdir / "matrix.mtx.gz", "rb") as f:
        mat = sio.mmread(f).tocsc()
    keep = ftypes == "Gene Expression"
    mat = mat[keep, :]
    names = names[keep]
    _, uniq_idx = np.unique(names, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    mat = mat[uniq_idx, :].T.tocsr()  # barcodes x genes
    return mat, barcodes, names[uniq_idx]


def load_section_raw(sec: dict, *, directory=None, positions_name=None,
                     scalefactors_name="scalefactors_json.json") -> dict:
    sdir = PROC_DIR / sec["gsm"] if directory is None else Path(directory)
    mat, barcodes, genes = read_10x_mtx(sdir)
    sf = json.loads((sdir / scalefactors_name).read_text(encoding="utf-8"))
    um_per_px = 55.0 / float(sf["spot_diameter_fullres"])

    pos_file = sdir / (positions_name or "tissue_positions.csv")
    if not pos_file.exists():
        pos_file = sdir / "tissue_positions_list.csv"
    first_line = pos_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    if "in_tissue" in first_line:
        df_pos = pd.read_csv(pos_file)
        df_pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    else:
        df_pos = pd.read_csv(pos_file, header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
    df_pos["in_tissue"] = pd.to_numeric(df_pos["in_tissue"], errors="coerce").fillna(0).astype(int)
    df_pos = df_pos[df_pos["in_tissue"] == 1].set_index("barcode")

    common_bc = [b for b in barcodes if b in df_pos.index]
    bc_idx = {b: i for i, b in enumerate(barcodes)}
    row_sel = np.array([bc_idx[b] for b in common_bc], dtype=int)
    X = mat[row_sel, :].tocsr()
    pos_sub = df_pos.loc[common_bc]

    lib = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    pos_mask = lib > 0
    X = X[pos_mask, :].tocsr()
    pos_sub = pos_sub.iloc[pos_mask]
    lib = lib[pos_mask]

    xy_um = np.column_stack([
        pos_sub["pxl_col"].to_numpy(float) * um_per_px,
        pos_sub["pxl_row"].to_numpy(float) * um_per_px,
    ])
    ij = pos_sub[["array_row", "array_col"]].to_numpy(int)

    tree = cKDTree(xy_um)
    dists, _ = tree.query(xy_um, k=min(2, len(xy_um)))
    pitch_um = float(np.median(dists[:, 1])) if dists.shape[1] > 1 else 100.0

    lookup = {(int(r), int(c)): idx for idx, (r, c) in enumerate(ij)}
    edges = []
    for idx, (r, c) in enumerate(ij):
        for dr, dc in ((0, 2), (1, 1), (1, -1)):
            nb = lookup.get((r + dr, c + dc))
            if nb is not None:
                edges.append((idx, nb))
    edges_arr = np.asarray(edges, dtype=int) if edges else np.zeros((0, 2), dtype=int)
    areas = np.full(len(xy_um), (np.sqrt(3.0) / 2.0) * (pitch_um ** 2), dtype=float)
    weights = np.full(len(edges_arr), 1.0 / np.sqrt(3.0), dtype=float)
    mesh = pw.finite_volume_mesh(xy_um, areas, edges_arr, weights, pitch=pitch_um, unit="um")

    return {"meta": sec, "X": X, "genes": genes, "lib": lib, "xy_um": xy_um, "pitch_um": pitch_um, "mesh": mesh}


def make_nmf_basis(X_log: np.ndarray, rank: int = 6, seed: int = 20261127) -> np.ndarray:
    vars_g = X_log.var(axis=0)
    top_k = np.argsort(-vars_g)[:min(256, X_log.shape[1])]
    sub = np.maximum(X_log[:, top_k], 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nmf = NMF(n_components=rank, init="nndsvda", random_state=seed, max_iter=400)
        W = nmf.fit_transform(sub)
    row_s = W.sum(axis=1, keepdims=True)
    C = np.where(row_s > 0, W / np.maximum(row_s, 1e-12), 1.0 / rank)
    return C


def make_marker_basis(X_log: np.ndarray, gene_names: list[str]) -> np.ndarray:
    g2i = {g: i for i, g in enumerate(gene_names)}
    cols = []
    for mlist in LUNG_MARKERS.values():
        idxs = [g2i[g] for g in mlist if g in g2i]
        cols.append(X_log[:, idxs].mean(axis=1) if idxs else np.zeros(X_log.shape[0]))
    M = np.maximum(np.column_stack(cols), 0.0)
    rs = M.sum(axis=1, keepdims=True)
    return np.where(rs > 0, M / np.maximum(rs, 1e-12), 1.0 / M.shape[1])


def peak_rss_gib():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**30
    import resource
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size / (2**30 if sys.platform == "darwin" else 2**20)


def run_r_sota_paired(pg_counts: dict, dom_cols: dict, domain_spots: dict, sel_genes: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        keys = sorted(pg_counts.keys())
        pd.DataFrame({k: pg_counts[k] for k in keys}, index=sel_genes).to_csv(td_path / "pb_counts.csv")
        pd.DataFrame([{"sample_id": k, "patient_id": k.split("__")[0], "group": k.split("__")[1]} for k in keys]).to_csv(td_path / "pb_meta.csv", index=False)

        dkeys = sorted(dom_cols.keys())
        pd.DataFrame({k: dom_cols[k] for k in dkeys}, index=sel_genes).to_csv(td_path / "dom_counts.csv")
        pd.DataFrame([{"sample_cluster": k, "patient_id": k.split("__")[0], "group": k.split("__")[1], "cluster_id": k.split("__")[2], "spots": domain_spots[k]} for k in dkeys]).to_csv(td_path / "dom_meta.csv", index=False)

        r_script = td_path / "run_luad_r.R"
        r_script.write_text(f"""
suppressPackageStartupMessages({{
  library(edgeR)
  library(DESeq2)
  library(jsonlite)
}})
pb <- as.matrix(read.csv("{str(td_path / 'pb_counts.csv').replace(chr(92), '/')}", row.names=1, check.names=FALSE))
meta <- read.csv("{str(td_path / 'pb_meta.csv').replace(chr(92), '/')}")
meta$patient_id <- factor(meta$patient_id)
meta$group <- factor(meta$group, levels=c("Preinvasive", "LUAD"))

t0 <- proc.time()[3]
y <- DGEList(counts=pb)
y <- normLibSizes(y)
des <- model.matrix(~ patient_id + group, data=meta)
y <- estimateDisp(y, des)
fit <- glmQLFit(y, des)
qlf <- glmQLFTest(fit, coef="groupLUAD")
tab_e <- qlf$table
tab_e$FDR <- p.adjust(tab_e$PValue, method="BH")
t_edger <- proc.time()[3] - t0

t0 <- proc.time()[3]
dds <- suppressMessages(DESeqDataSetFromMatrix(countData=pb, colData=meta, design=~ patient_id + group))
dds <- suppressMessages(DESeq(dds, quiet=TRUE))
res_d <- as.data.frame(results(dds, contrast=c("group", "LUAD", "Preinvasive")))
t_deseq2 <- proc.time()[3] - t0

t0 <- proc.time()[3]
dc <- as.matrix(read.csv("{str(td_path / 'dom_counts.csv').replace(chr(92), '/')}", row.names=1, check.names=FALSE))
dm <- read.csv("{str(td_path / 'dom_meta.csv').replace(chr(92), '/')}")
# Keep stage pairs with at least 10 spots per patient/domain/stage. A
# compartment must have 10 qualifying donors, selected without gene outcomes.
pair_id <- interaction(dm$patient_id, dm$cluster_id, drop=TRUE)
keep_pair <- names(which(tapply(dm$spots >= 10, pair_id, function(z) length(z) == 2 && all(z))))
dm <- dm[pair_id %in% keep_pair, , drop=FALSE]
supported <- names(which(table(dm$cluster_id) >= 20))
dm <- droplevels(dm[dm$cluster_id %in% supported, , drop=FALSE])
dm$patient_id <- factor(dm$patient_id)
dm$cluster_id <- factor(dm$cluster_id)
invasive <- as.numeric(dm$group == "LUAD")
baseline <- model.matrix(~ 0 + interaction(patient_id, cluster_id, drop=TRUE), dm)
patient_shift <- model.matrix(~ 0 + patient_id, dm) * invasive
domain_shift <- model.matrix(~ cluster_id, dm)[, -1, drop=FALSE] * invasive
des_d <- cbind(baseline, patient_shift, domain_shift)
stopifnot(ncol(domain_shift) >= 1, qr(des_d)$rank == ncol(des_d), nrow(des_d) > ncol(des_d))
dc <- dc[, dm$sample_cluster, drop=FALSE]
yd <- normLibSizes(DGEList(counts=dc))
yd <- estimateDisp(yd, des_d)
fit_d <- glmQLFit(yd, des_d)
qlf_d <- glmQLFTest(fit_d, coef=seq.int(ncol(des_d)-ncol(domain_shift)+1, ncol(des_d)))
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
  shared_domain_QLF = list(patients_per_domain=as.list(table(dm$cluster_id)/2), residual_df=nrow(des_d)-ncol(des_d), n_fdr05=sum(tab_dsp$FDR < 0.05, na.rm=TRUE), n_p05=sum(tab_dsp$PValue < 0.05, na.rm=TRUE), wall_seconds=round(t_dsp, 2))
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
    sections = manifest["sections"]

    # Pass 1: find common genes across all 45 sections (fast: only read features.tsv.gz!)
    common = None
    for sec in sections:
        with gzip.open(PROC_DIR / sec["gsm"] / "features.tsv.gz", "rt", encoding="utf-8") as f:
            rows = [line.strip().split("\t") for line in f if line.strip()]
        gset = {r[1] if len(r) > 1 else r[0] for r in rows if (len(r) <= 2 or r[2] == "Gene Expression")}
        common = gset if common is None else (common & gset)
    common_list = sorted(common)
    print(f"Common genes across {len(sections)} sections: {len(common_list):,}")

    # Compute detection and mean expression across all 45 sections.
    det_sum = np.zeros(len(common_list), dtype=np.float64)
    cp10k_sum = np.zeros(len(common_list), dtype=np.float64)
    total_spots = 0
    pitches = []
    for i_s, sec in enumerate(sections):
        item = load_section_raw(sec)
        X = item["X"]
        lib = item["lib"]
        n_s = len(lib)
        total_spots += n_s
        pitches.append(item["pitch_um"])
        g2i = {g: i for i, g in enumerate(item["genes"])}
        col_sel = np.array([g2i[g] for g in common_list], dtype=int)
        Xc = X[:, col_sel].tocsr()
        # Zero-allocation column nnz count
        nnz_per_col = np.bincount(Xc.indices, minlength=len(common_list))
        det_sum += nnz_per_col / n_s
        # Row-scaled sum per col: (10000 / lib) @ Xc
        cp10k_sum += ((10000.0 / lib) @ Xc) / n_s
        del item, X, Xc
        if (i_s + 1) % 15 == 0:
            gc.collect()
            print(f"  Gene-selection pass: {i_s+1}/{len(sections)} sections ({total_spots:,} spots)...")

    det_frac = det_sum / len(sections)
    mean_cp10k = cp10k_sum / len(sections)
    eligible = det_frac >= 0.05
    score = np.where(eligible, mean_cp10k, -1.0)
    top_idx = np.argsort(-score)[:2000]
    sel_set = {common_list[i] for i in top_idx if eligible[i]}
    for g in FORCED_GENES:
        if g in common:
            sel_set.add(g)
    sel_genes = sorted(sel_set)
    print(f"Pass 1 done: {total_spots:,} spots, median pitch {np.median(pitches):.2f} um, selected {len(sel_genes)} genes")

    # Pass 2: stream all 45 sections through PhysWave (primary NMF-6 + marker sensitivity) and accumulate R counts + Wilcoxon
    t_pw0 = time.perf_counter()
    wavelengths = [250.0, 600.0, 1400.0]
    nmf_tables = []
    mk_tables = []
    pg_counts: dict[str, np.ndarray] = {}
    dom_cols: dict[str, np.ndarray] = {}
    domain_spots = {}
    unassigned_spots = 0
    rng = np.random.default_rng(20261127)
    pre_spots, luad_spots = [], []

    for i_s, sec in enumerate(sections):
        item = load_section_raw(sec)
        g2i = {g: i for i, g in enumerate(item["genes"])}
        col_idx = np.array([g2i[g] for g in sel_genes], dtype=int)
        X_sub = item["X"][:, col_idx].toarray().astype(np.float64)
        lib = item["lib"]
        X_log = np.log1p(X_sub * (10000.0 / lib[:, None]))

        # Pseudobulk counts
        pkey = f"{sec['patient_id']}__{sec['group']}"
        pg_counts[pkey] = pg_counts.get(pkey, np.zeros(len(sel_genes), dtype=np.int64)) + X_sub.sum(axis=0).astype(np.int64)

        # Projection can use a slide-specific basis. The interaction comparator
        # needs the same biological labels on every slide.
        C_nmf = make_nmf_basis(X_log, rank=6, seed=20261127)
        C_mk = make_marker_basis(X_log, sel_genes)
        winners = C_mk == C_mk.max(axis=1, keepdims=True)
        unique_winner = winners.sum(axis=1) == 1
        unassigned_spots += int((~unique_winner).sum())
        for d, name in enumerate(LUNG_MARKERS):
            mask = winners[:, d] & unique_winner
            if mask.any():
                dkey = f"{pkey}__{name}"
                domain_spots[dkey] = domain_spots.get(dkey, 0) + int(mask.sum())
                values = X_sub[mask].sum(axis=0).astype(np.int64)
                dom_cols[dkey] = dom_cols.get(dkey, 0) + values

        # Sample spots for Wilcoxon audit (first 300 genes)
        take = rng.choice(len(X_log), size=min(600, len(X_log)), replace=False)
        if sec["group"] == "Preinvasive":
            pre_spots.append(X_log[take, :300])
        else:
            luad_spots.append(X_log[take, :300])

        obs = pd.DataFrame({
            "patient_id": sec["patient_id"],
            "section_id": sec["gsm"],
            "group": sec["group"],
            "in_tissue": True,
            "exposure": np.ones(len(lib), dtype=float),
        })
        adata_nmf = ad.AnnData(
            X=X_sub, obs=obs, var=pd.DataFrame(index=sel_genes),
            obsm={"spatial": item["xy_um"], "composition": C_nmf},
            layers={"log1p_cp10k": X_log}, uns={"spatial_unit": "um"},
        )
        t_n = pw.analyze_section(
            adata_nmf, wavelengths, mesh=item["mesh"], layer="log1p_cp10k", counts=False,
            reference="none", nugget_power=2, trace_options={"mode": "auto", "probes": 96, "seed": 20261127}, block_size=128,
        )
        nmf_tables.append(t_n[["patient_id", "section_id", "group", "gene", "wavelength", "total", "composition", "adjusted", "debiased"]])

        adata_nmf.obsm["composition"] = C_mk
        t_m = pw.analyze_section(
            adata_nmf, wavelengths, mesh=item["mesh"], layer="log1p_cp10k", counts=False,
            reference="none", nugget_power=2, trace_options={"mode": "auto", "probes": 96, "seed": 20261127}, block_size=128,
        )
        mk_tables.append(t_m[["patient_id", "section_id", "group", "gene", "wavelength", "debiased"]])

        del item, X_sub, X_log, adata_nmf, t_n, t_m
        if (i_s + 1) % 10 == 0 or (i_s + 1) == len(sections):
            gc.collect()
            rss = peak_rss_gib()
            print(f"  PhysWave pass: {i_s+1}/{len(sections)} sections done (peak RSS={rss:.3f} GiB)...")

    tbl_nmf = pd.concat(nmf_tables, ignore_index=True)
    tbl_mk = pd.concat(mk_tables, ignore_index=True)

    def _compute_paired_stats(tbl: pd.DataFrame, *, primary: bool) -> dict:
        wls = [250.0, 600.0, 1400.0]
        pg = tbl.groupby(["patient_id", "group", "gene", "wavelength"], as_index=False)["debiased"].mean()
        pats = sorted(pg["patient_id"].unique(), key=lambda x: int(x[1:]))
        Y_pre = np.zeros((len(pats), len(sel_genes), len(wls)), dtype=float)
        Y_luad = np.zeros((len(pats), len(sel_genes), len(wls)), dtype=float)
        for m, wl in enumerate(wls):
            sub_p = pg[(pg["wavelength"] == wl) & (pg["group"] == "Preinvasive")].pivot(index="patient_id", columns="gene", values="debiased")
            sub_l = pg[(pg["wavelength"] == wl) & (pg["group"] == "LUAD")].pivot(index="patient_id", columns="gene", values="debiased")
            Y_pre[:, :, m] = sub_p.loc[pats, sel_genes].to_numpy(float)
            Y_luad[:, :, m] = sub_l.loc[pats, sel_genes].to_numpy(float)
        diff = Y_luad - Y_pre
        if primary:
            # Compact reusable source for exact inference and patient-level displays.
            np.savez_compressed(OUT_SUMMARY.with_name("v2_cohort5_paired_effects.npz"),
                                patients=np.asarray(pats), genes=np.asarray(sel_genes),
                                wavelengths_um=wls, differences=diff)
            print("Enumerating all paired assignments...", flush=True)
            pr = pw.paired_sign_flip_test(diff)
            pr_fc = pw.paired_sign_flip_test((diff[:, :, 0] - diff[:, :, 2])[:, :, None])
        else:
            pr = pr_fc = None
        fc_diff = diff[:, :, 0] - diff[:, :, 2]
        design = np.ones((len(pats), 1), dtype=float)
        contrast = np.array([1.0])
        eb_bands = [pw.moderated_model(diff[:, :, m], design, contrast) for m in range(len(wls))]
        eb_fc = pw.moderated_model(fc_diff, design, contrast)
        return {"pats": pats, "diff": diff, "pr": pr, "pr_fc": pr_fc, "eb_bands": eb_bands, "eb_fc": eb_fc}

    st_nmf = _compute_paired_stats(tbl_nmf, primary=True)
    st_mk = _compute_paired_stats(tbl_mk, primary=False)
    t_pw = time.perf_counter() - t_pw0
    peak_memory = peak_rss_gib()
    print(f"PhysWave streaming + paired inference completed in {t_pw:.2f} s, peak RSS = {peak_memory:.3f} GiB")

    comp_corrs = {
        str(wl): round(float(stats.spearmanr(st_nmf["eb_bands"][m]["effect"], st_mk["eb_bands"][m]["effect"])[0]), 4)
        for m, wl in enumerate([250, 600, 1400])
    }
    tbl_nmf["comp_share"] = tbl_nmf["composition"] / np.maximum(tbl_nmf["total"], 1e-12)
    scale_share = {
        str(int(wl)): round(float(tbl_nmf[tbl_nmf["wavelength"] == wl].groupby("gene")["comp_share"].median().median() * 100.0), 2)
        for wl in wavelengths
    }

    rand_by_wl, eb_by_wl = {}, {}
    rand_union, eb_union = set(), set()
    for m, wl in enumerate([250, 600, 1400]):
        q_r = pw.adjust_pvalues(st_nmf["pr"]["p_band"][:, m], "bh")
        q_e = st_nmf["eb_bands"][m]["bh"]
        r_sig = {sel_genes[i] for i in range(len(sel_genes)) if q_r[i] < 0.05}
        e_sig = {sel_genes[i] for i in range(len(sel_genes)) if q_e[i] < 0.05}
        rand_by_wl[str(wl)] = len(r_sig)
        eb_by_wl[str(wl)] = len(e_sig)
        rand_union |= r_sig
        eb_union |= e_sig

    q_omni_rand = pw.adjust_pvalues(st_nmf["pr"]["p_omnibus"], "bh")
    rand_omni_sig = {sel_genes[i] for i in range(len(sel_genes)) if q_omni_rand[i] < 0.05}
    q_fc_rand = pw.adjust_pvalues(st_nmf["pr_fc"]["p_omnibus"], "bh")
    fc_rand_sig = {sel_genes[i] for i in range(len(sel_genes)) if q_fc_rand[i] < 0.05}
    fc_eb_sig = {sel_genes[i] for i in range(len(sel_genes)) if st_nmf["eb_fc"]["bh"][i] < 0.05}

    all_eb_p = np.concatenate([st_nmf["eb_bands"][m]["p"] for m in range(3)])
    all_eb_q = pw.adjust_pvalues(all_eb_p, "bh").reshape(3, len(sel_genes))
    eb_joint_unique = {sel_genes[i] for i in range(len(sel_genes)) if np.any(all_eb_q[:, i] < 0.05)}

    print("Running official Bioconductor R 4.6.2 paired comparators (edgeR, DESeq2, shared-marker domain QLF)...")
    r_out = run_r_sota_paired(pg_counts, dom_cols, domain_spots, sel_genes)
    r_df = r_out["per_gene"].set_index("gene")

    edger_sig = set(r_df[r_df["edger_fdr"] < 0.05].index)
    deseq2_sig = set(r_df[r_df["deseq2_fdr"] < 0.05].index)
    despace_sig = set(r_df[r_df["domain_qlf_fdr"] < 0.05].index)
    mean_de_union = edger_sig | deseq2_sig

    pw_only_rand = sorted(rand_omni_sig - mean_de_union)
    pw_only_eb = sorted(eb_union - mean_de_union)
    pw_not_despace_rand = sorted(rand_omni_sig - despace_sig)

    min_eb_p = np.min(np.column_stack([st_nmf["eb_bands"][m]["p"] for m in range(3)]), axis=1)
    best_wl_idx = np.argmin(np.column_stack([st_nmf["eb_bands"][m]["p"] for m in range(3)]), axis=1)
    best_eb_t = np.array([st_nmf["eb_bands"][best_wl_idx[i]]["t"][i] for i in range(len(sel_genes))])
    rho_edger, p_edger = stats.spearmanr(-np.log10(np.clip(min_eb_p, 1e-12, 1.0)), -np.log10(np.clip(r_df.loc[sel_genes, "edger_p"].fillna(1.0), 1e-12, 1.0)))
    rho_deseq, p_deseq = stats.spearmanr(-np.log10(np.clip(min_eb_p, 1e-12, 1.0)), -np.log10(np.clip(r_df.loc[sel_genes, "deseq2_p"].fillna(1.0), 1e-12, 1.0)))
    rho_dsp, p_dsp = stats.spearmanr(-np.log10(np.clip(min_eb_p, 1e-12, 1.0)), -np.log10(np.clip(r_df.loc[sel_genes, "domain_qlf_p"].fillna(1.0), 1e-12, 1.0)))

    omni_df = pd.DataFrame({
        "gene": sel_genes,
        "statistic": st_nmf["pr"]["omnibus"],
        "p_randomization": st_nmf["pr"]["p_omnibus"],
        "q_randomization": q_omni_rand,
        "min_eb_p": min_eb_p,
        "best_eb_t": best_eb_t,
        "best_wl_um": [[250, 600, 1400][int(k)] for k in best_wl_idx],
        "fc_eb_t": st_nmf["eb_fc"]["t"],
        "fc_eb_q": st_nmf["eb_fc"]["bh"],
    }).set_index("gene").join(r_df)
    top_omni = omni_df.sort_values(["q_randomization", "p_randomization", "statistic"], ascending=[True, True, False]).head(30)
    top_pw_only = omni_df.loc[omni_df.index.isin(pw_only_rand)].sort_values(["q_randomization", "p_randomization", "statistic"], ascending=[True, True, False]).head(30) if pw_only_rand else pd.DataFrame()

    pre_mat, luad_mat = np.vstack(pre_spots), np.vstack(luad_spots)
    wilc_p = [stats.mannwhitneyu(luad_mat[:, j], pre_mat[:, j], alternative="two-sided").pvalue for j in range(300)]
    n_wilc_sig = int((pw.adjust_pvalues(np.asarray(wilc_p), "bh") < 0.05).sum())

    summary = {
        "accession": "GSE307534",
        "citation": manifest["citation"],
        "n_sections": len(sections),
        "n_paired_patients": manifest["n_paired_patients"],
        "n_preinvasive_sections": manifest["n_preinvasive_sections"],
        "n_luad_sections": manifest["n_luad_sections"],
        "total_spots": int(total_spots),
        "median_pitch_um": round(float(np.median(pitches)), 2),
        "n_common_genes": len(common_list),
        "n_tested_genes": len(sel_genes),
        "wavelengths_um": [250, 600, 1400],
        "permutations": 2 ** len(st_nmf["pats"]),
        "two_sided_distinct_patterns": st_nmf["pr"]["patterns_evaluated"],
        "domain_assignment": {"markers": LUNG_MARKERS, "unassigned_ties_or_no_signal": unassigned_spots,
                              "counts_per_patient_stage_domain": domain_spots,
                              "rule": "Unique strongest fixed marker-panel mean log1p(CP10K); tied scores excluded.",
                              "support": "At least 10 spots in each stage per donor/domain, at least 10 paired donors per domain."},
        "performance": {
            "physwave_wall_seconds": round(t_pw, 2),
            "total_wall_seconds": round(time.perf_counter() - t0, 2),
            "peak_rss_gib": round(peak_memory, 3),
        },
        "scale_median_comp_share_pct": scale_share,
        "nmf_vs_marker_spearman_rho": comp_corrs,
        "discoveries": {
            "physwave_exact_rand_by_wl": rand_by_wl,
            "physwave_exact_rand_union": len(rand_union),
            "physwave_exact_rand_omnibus": len(rand_omni_sig),
            "physwave_eb_by_wl": eb_by_wl,
            "physwave_eb_union": len(eb_union),
            "physwave_eb_joint_unique": len(eb_joint_unique),
            "physwave_fine_vs_coarse_rand": len(fc_rand_sig),
            "physwave_fine_vs_coarse_eb": len(fc_eb_sig),
            "spot_wilcoxon_first300_tested": n_wilc_sig,
            "r_sota": r_out["summary"],
            "physwave_rand_omni_not_in_mean_de": len(pw_only_rand),
            "physwave_eb_union_not_in_mean_de": len(pw_only_eb),
            "physwave_rand_omni_not_in_domain_qlf": len(pw_not_despace_rand),
        },
        "spearman_vs_comparators": {
            "vs_edgeR": {"rho": round(float(rho_edger), 4), "p": float(p_edger)},
            "vs_DESeq2": {"rho": round(float(rho_deseq), 4), "p": float(p_deseq)},
            "vs_domain_QLF": {"rho": round(float(rho_dsp), 4), "p": float(p_dsp)},
        },
        "top_exact_omnibus_genes": [
            {
                "gene": str(g),
                "best_wl_um": int(row["best_wl_um"]),
                "best_eb_t": round(float(row["best_eb_t"]), 3),
                "stat": round(float(row["statistic"]), 3),
                "p_rand": float(row["p_randomization"]),
                "q_rand": float(row["q_randomization"]),
                "edger_fdr": float(row["edger_fdr"]) if pd.notna(row["edger_fdr"]) else 1.0,
                "deseq2_fdr": float(row["deseq2_fdr"]) if pd.notna(row["deseq2_fdr"]) else 1.0,
                "domain_qlf_fdr": float(row["domain_qlf_fdr"]) if pd.notna(row["domain_qlf_fdr"]) else 1.0,
            }
            for g, row in top_omni.iterrows()
        ],
        "top_physwave_only_spatial_genes": [
            {
                "gene": str(g),
                "best_wl_um": int(row["best_wl_um"]),
                "best_eb_t": round(float(row["best_eb_t"]), 3),
                "stat": round(float(row["statistic"]), 3),
                "p_rand": float(row["p_randomization"]),
                "q_rand": float(row["q_randomization"]),
                "edger_fdr": float(row["edger_fdr"]) if pd.notna(row["edger_fdr"]) else 1.0,
                "deseq2_fdr": float(row["deseq2_fdr"]) if pd.notna(row["deseq2_fdr"]) else 1.0,
                "domain_qlf_fdr": float(row["domain_qlf_fdr"]) if pd.notna(row["domain_qlf_fdr"]) else 1.0,
            }
            for g, row in top_pw_only.iterrows()
        ],
        "per_gene_table": [
            {
                "gene": str(g),
                "best_wl_um": int(row["best_wl_um"]),
                "best_eb_t": round(float(row["best_eb_t"]), 4),
                "min_eb_p": float(row["min_eb_p"]),
                "p_rand": float(row["p_randomization"]),
                "q_rand": float(row["q_randomization"]),
                "edger_p": float(row["edger_p"]) if pd.notna(row["edger_p"]) else 1.0,
                "edger_fdr": float(row["edger_fdr"]) if pd.notna(row["edger_fdr"]) else 1.0,
                "deseq2_fdr": float(row["deseq2_fdr"]) if pd.notna(row["deseq2_fdr"]) else 1.0,
                "domain_qlf_fdr": float(row["domain_qlf_fdr"]) if pd.notna(row["domain_qlf_fdr"]) else 1.0,
            }
            for g, row in omni_df.iterrows()
        ],
    }

    summary["inference_notes"] = INFERENCE_NOTES
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    print("\n=== COHORT 5 (LUAD PROGRESSION GSE307534, 20 PAIRED PATIENTS, 503,991 SPOTS) SUMMARY ===")
    print(json.dumps(summary["discoveries"], indent=2))
    print("Scale comp share (%):", scale_share)
    print("NMF vs Marker rho:", comp_corrs)
    print("Spearman vs comparators:", summary["spearman_vs_comparators"])
    print("Leading genes by omnibus q:", [(x["gene"], x["q_rand"]) for x in summary["top_exact_omnibus_genes"][:15]])
    print("Omnibus calls outside the two mean-expression lists:",
          [x["gene"] for x in summary["top_physwave_only_spatial_genes"]])


if __name__ == "__main__":
    main()
