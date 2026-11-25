#!/usr/bin/env Rscript
# Real Bioconductor R SOTA Comparator Benchmark for PhysWave v2.0
# Runs official DESpace 2.4.1 (DESpace2 dsp_test), edgeR 4.10.7 (QLF),
# DESeq2 1.52.0, and nnSVG 1.16.1 on exported real cohorts & matched NB simulations.

.libPaths(c("D:/physwave_paper/.r_lib", .libPaths()))
suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
  library(jsonlite)
  library(edgeR)
  library(limma)
  library(DESeq2)
  library(SpatialExperiment)
  library(SingleCellExperiment)
  library(DESpace)
  library(nnSVG)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript run_v2_r_sota_baselines.R <tmp_dir> <out_json>")
}
tmp_dir <- args[1]
out_json <- args[2]

read_sparse_counts <- function(dir_path) {
  mat <- readMM(file.path(dir_path, "counts.mtx"))
  mat <- as(mat, "CsparseMatrix")
  genes <- fread(file.path(dir_path, "genes.tsv"), header = FALSE)[[1]]
  spots <- fread(file.path(dir_path, "spots.tsv"), header = FALSE)[[1]]
  rownames(mat) <- genes
  colnames(mat) <- spots
  mat
}

run_pseudobulk_edger_deseq2 <- function(pb_csv, meta_csv, ref_level, case_level) {
  t0 <- proc.time()[["elapsed"]]
  pb <- fread(pb_csv)
  genes <- pb[[1]]
  mat <- as.matrix(pb[, -1, with = FALSE])
  rownames(mat) <- genes
  mat <- round(mat)
  storage.mode(mat) <- "integer"

  meta <- fread(meta_csv)
  meta <- meta[match(colnames(mat), meta$sample_id), ]
  meta$condition <- factor(meta$condition, levels = c(ref_level, case_level))

  # 1. edgeR QLF
  t_e0 <- proc.time()[["elapsed"]]
  y <- DGEList(counts = mat, group = meta$condition)
  y <- calcNormFactors(y)
  design <- model.matrix(~ condition, data = meta)
  y <- estimateDisp(y, design)
  fit <- glmQLFit(y, design)
  qlf <- glmQLFTest(fit, coef = 2)
  etab <- topTags(qlf, n = Inf, sort.by = "none")$table
  t_edger <- proc.time()[["elapsed"]] - t_e0

  # 2. DESeq2 Wald
  t_d0 <- proc.time()[["elapsed"]]
  dds <- suppressMessages(DESeqDataSetFromMatrix(countData = mat, colData = as.data.frame(meta), design = ~ condition))
  dds <- suppressMessages(DESeq(dds, quiet = TRUE))
  res <- results(dds, contrast = c("condition", case_level, ref_level))
  dtab <- as.data.frame(res)
  t_deseq2 <- proc.time()[["elapsed"]] - t_d0

  list(
    n_genes = nrow(mat),
    n_samples = ncol(mat),
    edgeR_QLF = list(
      version = as.character(packageVersion("edgeR")),
      wall_seconds = round(t_edger, 4),
      n_fdr05 = sum(!is.na(etab$FDR) & etab$FDR < 0.05),
      n_p05 = sum(!is.na(etab$PValue) & etab$PValue < 0.05),
      genes = rownames(etab),
      logFC = as.numeric(etab$logFC),
      pvalue = as.numeric(etab$PValue),
      fdr = as.numeric(etab$FDR)
    ),
    DESeq2 = list(
      version = as.character(packageVersion("DESeq2")),
      wall_seconds = round(t_deseq2, 4),
      n_fdr05 = sum(!is.na(dtab$padj) & dtab$padj < 0.05),
      n_p05 = sum(!is.na(dtab$pvalue) & dtab$pvalue < 0.05),
      genes = rownames(dtab),
      log2FoldChange = as.numeric(dtab$log2FoldChange),
      pvalue = as.numeric(dtab$pvalue),
      padj = as.numeric(dtab$padj)
    ),
    total_wall_seconds = round(proc.time()[["elapsed"]] - t0, 4)
  )
}

run_despace2_cohort <- function(dir_path, min_counts = 20, min_non_zero = 10) {
  t0 <- proc.time()[["elapsed"]]
  counts <- read_sparse_counts(dir_path)
  obs <- fread(file.path(dir_path, "obs.csv"))
  obs <- obs[match(colnames(counts), obs$spot_id), ]
  coords <- as.matrix(obs[, .(x, y)])
  rownames(coords) <- obs$spot_id

  spe <- SpatialExperiment(
    assays = list(counts = counts),
    colData = DataFrame(
      sample_id = factor(obs$sample_id),
      condition = factor(obs$condition),
      cluster_id = factor(obs$cluster_id),
      row.names = obs$spot_id
    ),
    spatialCoords = coords
  )

  res <- suppressWarnings(suppressMessages(
    DESpace::dsp_test(
      spe,
      cluster_col = "cluster_id",
      sample_col = "sample_id",
      condition_col = "condition",
      test = "QLF",
      min_counts = min_counts,
      min_non_zero_spots = min_non_zero,
      filter_gene = FALSE,
      filter_cluster = TRUE,
      verbose = FALSE
    )
  ))
  wall <- proc.time()[["elapsed"]] - t0
  gtab <- if (is.data.frame(res)) res else as.data.frame(res$gene_results)
  fdr_col <- intersect(c("FDR", "fdr", "padj"), colnames(gtab))[1]
  p_col <- intersect(c("PValue", "pvalue", "P.Value", "p_val"), colnames(gtab))[1]
  gene_col <- intersect(c("gene_id", "gene"), colnames(gtab))[1]
  gnames <- if (!is.na(gene_col)) as.character(gtab[[gene_col]]) else rownames(gtab)

  list(
    version = as.character(packageVersion("DESpace")),
    wall_seconds = round(wall, 4),
    n_input_genes = nrow(counts),
    n_tested_genes = nrow(gtab),
    n_spots = ncol(counts),
    n_fdr05 = sum(!is.na(gtab[[fdr_col]]) & gtab[[fdr_col]] < 0.05),
    n_p05 = sum(!is.na(gtab[[p_col]]) & gtab[[p_col]] < 0.05),
    genes = gnames,
    pvalue = as.numeric(gtab[[p_col]]),
    fdr = as.numeric(gtab[[fdr_col]])
  )
}

run_nnsvg_section <- function(dir_path) {
  t0 <- proc.time()[["elapsed"]]
  counts <- read_sparse_counts(dir_path)
  obs <- fread(file.path(dir_path, "obs.csv"))
  obs <- obs[match(colnames(counts), obs$spot_id), ]
  coords <- as.matrix(obs[, .(x, y)])
  rownames(coords) <- obs$spot_id

  # log1p(CP10K) logcounts matching PhysWave/standard pipeline
  lib <- Matrix::colSums(counts)
  lib[lib <= 0] <- 1
  norm_mat <- Matrix::t(Matrix::t(counts) / lib) * 1e4
  logc <- log1p(norm_mat)

  spe <- SpatialExperiment(
    assays = list(counts = counts, logcounts = logc),
    colData = DataFrame(row.names = obs$spot_id),
    spatialCoords = coords
  )

  res_spe <- suppressWarnings(suppressMessages(
    nnSVG::nnSVG(spe, assay_name = "logcounts", n_threads = 1, verbose = FALSE)
  ))
  wall <- proc.time()[["elapsed"]] - t0
  rd <- as.data.frame(rowData(res_spe))
  list(
    version = as.character(packageVersion("nnSVG")),
    wall_seconds = round(wall, 4),
    n_genes = nrow(counts),
    n_spots = ncol(counts),
    seconds_per_gene = round(wall / max(nrow(counts), 1), 4),
    extrapolated_1000_genes_seconds = round((wall / max(nrow(counts), 1)) * 1000, 2),
    n_fdr05_svg = sum(!is.na(rd$padj) & rd$padj < 0.05),
    median_lengthscale_l = median(rd$l, na.rm = TRUE)
  )
}

cat("[R] Running GSE220442 pseudobulk edgeR + DESeq2...\n")
ad_pb <- run_pseudobulk_edger_deseq2(
  file.path(tmp_dir, "ad_pb_counts.csv"),
  file.path(tmp_dir, "ad_pb_meta.csv"),
  "control", "AD"
)
cat(sprintf("[R] AD edgeR FDR<0.05: %d / %d (%.2fs); DESeq2 FDR<0.05: %d / %d (%.2fs)\n",
            ad_pb$edgeR_QLF$n_fdr05, ad_pb$n_genes, ad_pb$edgeR_QLF$wall_seconds,
            ad_pb$DESeq2$n_fdr05, ad_pb$n_genes, ad_pb$DESeq2$wall_seconds))

cat("[R] Running STDS0000056 pseudobulk edgeR + DESeq2...\n")
st_pb <- run_pseudobulk_edger_deseq2(
  file.path(tmp_dir, "st_pb_counts.csv"),
  file.path(tmp_dir, "st_pb_meta.csv"),
  "2DPI", "15DPI"
)
cat(sprintf("[R] Stereo-seq edgeR FDR<0.05: %d / %d (%.2fs); DESeq2 FDR<0.05: %d / %d (%.2fs)\n",
            st_pb$edgeR_QLF$n_fdr05, st_pb$n_genes, st_pb$edgeR_QLF$wall_seconds,
            st_pb$DESeq2$n_fdr05, st_pb$n_genes, st_pb$DESeq2$wall_seconds))

cat("[R] Running DESpace2 (DESpace::dsp_test) on real GSE220442 Visium AD...\n")
ad_despace2 <- run_despace2_cohort(file.path(tmp_dir, "ad_visium_despace"))
cat(sprintf("[R] AD DESpace2 tested=%d, p<0.05=%d, FDR<0.05=%d (%.2fs)\n",
            ad_despace2$n_tested_genes, ad_despace2$n_p05, ad_despace2$n_fdr05, ad_despace2$wall_seconds))

cat("[R] Running nnSVG (single-slice, 1 thread) on GSE220442_1_1 (50 HVGs)...\n")
ad_nnsvg <- run_nnsvg_section(file.path(tmp_dir, "ad_nnsvg_sec"))
cat(sprintf("[R] nnSVG 50 genes on %d spots: %.2fs (%.3fs/gene, ~%.0fs for 1000 genes), SVG FDR<0.05=%d/50\n",
            ad_nnsvg$n_spots, ad_nnsvg$wall_seconds, ad_nnsvg$seconds_per_gene,
            ad_nnsvg$extrapolated_1000_genes_seconds, ad_nnsvg$n_fdr05_svg))

cat("[R] Running DESpace2 on matched 10v10 NB simulated cohorts...\n")
sim_root <- file.path(tmp_dir, "sim_despace")
sim_manifest <- fromJSON(file.path(sim_root, "sim_manifest.json"), simplifyVector = FALSE)
sim_results <- list()
for (sc in names(sim_manifest)) {
  cohorts <- sim_manifest[[sc]]
  cat(sprintf("  [DESpace2 sim] scenario=%s (%d cohorts)\n", sc, length(cohorts)))
  sc_rows <- list()
  for (item in cohorts) {
    cdir <- file.path(sim_root, item$subdir)
    res <- tryCatch(
      run_despace2_cohort(cdir, min_counts = 1, min_non_zero = 1),
      error = function(e) list(error = conditionMessage(e))
    )
    res$cohort_idx <- item$cohort_idx
    res$affected_genes <- item$affected_genes
    sc_rows[[length(sc_rows) + 1]] <- res
  }
  sim_results[[sc]] <- sc_rows
}

payload <- list(
  r_version = R.version.string,
  bioconductor_version = as.character(BiocManager::version()),
  packages = list(
    edgeR = as.character(packageVersion("edgeR")),
    limma = as.character(packageVersion("limma")),
    DESeq2 = as.character(packageVersion("DESeq2")),
    DESpace = as.character(packageVersion("DESpace")),
    nnSVG = as.character(packageVersion("nnSVG")),
    SpatialExperiment = as.character(packageVersion("SpatialExperiment"))
  ),
  ad_gse220442 = list(
    pseudobulk = ad_pb,
    despace2 = ad_despace2,
    nnsvg_single_section = ad_nnsvg
  ),
  stereoseq_stds0000056 = list(
    pseudobulk = st_pb
  ),
  sim_despace2 = sim_results
)

writeLines(toJSON(payload, auto_unbox = TRUE, pretty = TRUE, na = "null"), out_json)
cat("[R] SAVED:", out_json, "\n")
