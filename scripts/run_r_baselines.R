#!/usr/bin/env Rscript
# =============================================================================
# PhysWave R baseline runner (stub, ready for future execution)
# =============================================================================
# Purpose
#   Run the R-only SOTA spatial baselines on a standardized PhysWave cohort:
#     * DESeq2 / edgeR pseudobulk mean DE
#     * SPARK-X (single-slice SVG)
#     * nnSVG (single-slice SVG)
#     * DESpace / DESpace2 (domain-level differential spatial patterns)
#     * SPADE, TESSERA, STcompare, Celina (if installed)
#
# Input contract (same as scripts/python_baselines.py)
#   A directory containing one or more .h5ad files, or an .rds list of
#   SpatialExperiment/SingleCellExperiment objects, with:
#     obs$patient_id, obs$section_id, obs$condition
#     obsm$spatial (micrometres)
#     layers$counts
#   .h5ad import needs zellkonverter + basilisk (or export CSV from Python).
#
# This script NEVER installs packages and NEVER writes outside data/derived/.
#
# Usage
#   Rscript scripts/run_r_baselines.R \
#       --cohort data/processed/GSE220442/GSE220442_cohort.h5ad \
#       --out data/derived/r_baselines_GSE220442 \
#       --modules deseq2,edger,sparkx,nnsvg,despace
#
#   Rscript scripts/run_r_baselines.R --check   # report installed packages
# =============================================================================

suppressPackageStartupMessages({
  library(optparse)
  library(Matrix)
})

option_list <- list(
  make_option("--cohort", type = "character", default = NULL,
              help = "Cohort .h5ad/.rds file or directory of .h5ad files"),
  make_option("--out", type = "character",
              default = "data/derived/r_baselines",
              help = "Output directory (must be under data/)"),
  make_option("--modules", type = "character",
              default = "deseq2,edger,sparkx,nnsvg,despace",
              help = "Comma-separated modules"),
  make_option("--condition-col", type = "character", default = "condition"),
  make_option("--patient-col", type = "character", default = "patient_id"),
  make_option("--section-col", type = "character", default = "section_id"),
  make_option("--case-label", type = "character", default = "AD",
              help = "Case label; other labels are controls"),
  make_option("--fdr", type = "double", default = 0.05),
  make_option("--check", action = "store_true", default = FALSE,
              help = "Only report package availability")
)
opt <- parse_args(OptionParser(option_list = option_list))

required <- list(
  deseq2  = c("DESeq2"),
  edger   = c("edgeR", "limma"),
  sparkx  = c("SPARK"),
  nnsvg   = c("nnSVG", "SpatialExperiment", "SingleCellExperiment"),
  despace = c("DESpace", "SpatialExperiment", "SingleCellExperiment"),
  spade   = c("SPADE"),
  tessera = c("TESSERA"),
  stcompare = c("STcompare"),
  celina  = c("Celina")
)

have_pkg <- function(p) requireNamespace(p, quietly = TRUE)

package_report <- function() {
  all_pkgs <- sort(unique(unlist(required)))
  data.frame(
    package = all_pkgs,
    installed = vapply(all_pkgs, have_pkg, logical(1)),
    row.names = NULL
  )
}

if (opt$check) {
  print(package_report(), row.names = FALSE)
  quit(status = 0)
}

if (is.null(opt$cohort)) {
  stop("--cohort is required (or use --check)")
}

# --- file ownership guard ---------------------------------------------------
norm_path <- function(p) normalizePath(p, winslash = "/", mustWork = FALSE)
out_dir <- norm_path(opt$out)
if (!grepl("/data/", paste0(out_dir, "/"), fixed = TRUE)) {
  stop("--out must live under data/ (project file-ownership policy): ", out_dir)
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
log_file <- file.path(out_dir, "run_r_baselines.log")
log_con <- file(log_file, open = "wt")
sink(log_con, split = TRUE)
on.exit({ sink(); close(log_con) }, add = TRUE)

cat("PhysWave R baselines\n")
cat("Cohort:", opt$cohort, "\n")
cat("Output:", out_dir, "\n")
cat("Started:", format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"), "\n\n")
print(package_report(), row.names = FALSE)
cat("\n")

# --- import helpers ---------------------------------------------------------
# Preferred: zellkonverter -> SingleCellExperiment. Fallback: an .rds list.
read_cohort <- function(path) {
  if (dir.exists(path)) {
    h5 <- list.files(path, pattern = "\\.h5ad$", full.names = TRUE)
    if (length(h5) == 0) stop("No .h5ad files under ", path)
    path <- h5[[1]]
  }
  if (grepl("\\.rds$", path, ignore.case = TRUE)) {
    obj <- readRDS(path)
    if (!is.list(obj)) obj <- list(obj)
    return(obj)
  }
  if (!have_pkg("zellkonverter")) {
    stop("Reading .h5ad requires zellkonverter (Bioconductor). ",
         "Alternatively export counts/metadata to CSV from Python.")
  }
  sce <- zellkonverter::readH5AD(path)
  list(sce)
}

# Extract a spot x gene count matrix, spatial coordinates, and metadata from
# either a SingleCellExperiment/SpatialExperiment or a plain list.
extract_section <- function(x) {
  if (inherits(x, "SingleCellExperiment")) {
    counts <- SummarizedExperiment::assay(x, "counts")
    meta <- as.data.frame(SummarizedExperiment::colData(x))
    coords <- if ("spatial" %in% names(SingleCellExperiment::reducedDims(x)))
      SingleCellExperiment::reducedDim(x, "spatial") else NULL
    return(list(counts = counts, meta = meta, coords = coords))
  }
  if (is.list(x) && all(c("counts", "meta", "coords") %in% names(x))) {
    return(x)
  }
  stop("Unsupported cohort element: ", class(x)[1])
}

# --- 1. Pseudobulk DESeq2 ---------------------------------------------------
run_deseq2 <- function(sections, case_label, fdr) {
  if (!have_pkg("DESeq2")) {
    message("DESeq2 not installed; skipping.")
    return(NULL)
  }
  library(DESeq2)
  # Aggregate spots to patient x gene pseudobulk counts.
  patients <- unique(unlist(lapply(sections, function(s) s$meta[[opt$patient_col]])))
  genes <- Reduce(intersect, lapply(sections, function(s) rownames(s$counts)))
  mat <- matrix(0, nrow = length(patients), ncol = length(genes),
                dimnames = list(patients, genes))
  cond <- setNames(rep(NA_character_, length(patients)), patients)
  for (s in sections) {
    pid <- as.character(s$meta[[opt$patient_col]])
    for (p in unique(pid)) {
      idx <- pid == p
      # s$counts is genes x spots (Bioconductor convention).
      mat[p, ] <- mat[p, ] + Matrix::rowSums(s$counts[genes, idx, drop = FALSE])
      cond[p] <- as.character(s$meta[[opt$condition_col]][which(idx)[1]])
    }
  }
  coldata <- data.frame(
    condition = factor(ifelse(cond == case_label, "case", "control"),
                       levels = c("control", "case")),
    row.names = patients
  )
  dds <- DESeqDataSetFromMatrix(round(mat), coldata, ~ condition)
  dds <- DESeq(dds, quiet = TRUE)
  res <- results(dds, contrast = c("condition", "case", "control"))
  out <- as.data.frame(res)
  out$gene <- rownames(out)
  out$fdr <- p.adjust(out$pvalue, method = "BH")
  write.csv(out, file.path(out_dir, "deseq2_pseudobulk.csv"), row.names = FALSE)
  sum(out$fdr < fdr, na.rm = TRUE)
}

# --- 2. edgeR / limma pseudobulk -------------------------------------------
run_edger <- function(sections, case_label, fdr) {
  if (!have_pkg("edgeR") || !have_pkg("limma")) {
    message("edgeR/limma not installed; skipping.")
    return(NULL)
  }
  library(edgeR)
  library(limma)
  # Build pseudobulk as in run_deseq2 (kept separate for clarity).
  patients <- unique(unlist(lapply(sections, function(s) s$meta[[opt$patient_col]])))
  genes <- Reduce(intersect, lapply(sections, function(s) rownames(s$counts)))
  mat <- matrix(0, nrow = length(patients), ncol = length(genes),
                dimnames = list(patients, genes))
  cond <- setNames(rep(NA_character_, length(patients)), patients)
  for (s in sections) {
    pid <- as.character(s$meta[[opt$patient_col]])
    for (p in unique(pid)) {
      idx <- pid == p
      mat[p, ] <- mat[p, ] + Matrix::rowSums(s$counts[genes, idx, drop = FALSE])
      cond[p] <- as.character(s$meta[[opt$condition_col]][which(idx)[1]])
    }
  }
  group <- factor(ifelse(cond == case_label, "case", "control"),
                  levels = c("control", "case"))
  dge <- DGEList(counts = round(mat), group = group)
  keep <- filterByExpr(dge, group = group)
  dge <- dge[keep, , keep.lib.sizes = FALSE]
  dge <- calcNormFactors(dge)
  design <- model.matrix(~ group)
  v <- voom(dge, design)
  fit <- lmFit(v, design)
  fit <- eBayes(fit)
  tt <- topTable(fit, coef = 2, number = Inf, sort.by = "P")
  tt$gene <- rownames(tt)
  write.csv(tt, file.path(out_dir, "edger_limma_pseudobulk.csv"), row.names = FALSE)
  sum(tt$adj.P.Val < fdr, na.rm = TRUE)
}

# --- 3. SPARK-X (per section; single-slice SVG) -----------------------------
run_sparkx <- function(sections, fdr) {
  if (!have_pkg("SPARK")) {
    message("SPARK not installed; skipping.")
    return(NULL)
  }
  library(SPARK)
  all_res <- list()
  for (i in seq_along(sections)) {
    s <- sections[[i]]
    if (is.null(s$coords)) next
    sid <- unique(as.character(s$meta[[opt$section_col]]))[1]
    counts <- as.matrix(s$counts)
    # Normalize to CPM-like scale for SPARK-X.
    lib <- Matrix::colSums(counts)
    norm <- t(t(counts) / pmax(lib, 1) * 1e4)
    norm <- log1p(norm)
    # Keep expressed genes to stay CPU-friendly.
    keep <- Matrix::rowSums(counts > 0) >= 10
    res <- sparkx(norm[keep, , drop = FALSE], s$coords,
                  numCores = 1, option = "mixture")
    df <- res$res_mtest
    df$gene <- rownames(df)
    df$section_id <- sid
    all_res[[sid]] <- df
  }
  if (length(all_res) == 0) return(NULL)
  out <- do.call(rbind, all_res)
  write.csv(out, file.path(out_dir, "sparkx_single_slice.csv"), row.names = FALSE)
  sum(out$combinedPval < fdr, na.rm = TRUE)
}

# --- 4. nnSVG ---------------------------------------------------------------
run_nnsvg <- function(sections, fdr) {
  if (!have_pkg("nnSVG") || !have_pkg("SpatialExperiment")) {
    message("nnSVG/SpatialExperiment not installed; skipping.")
    return(NULL)
  }
  library(nnSVG)
  library(SpatialExperiment)
  all_res <- list()
  for (i in seq_along(sections)) {
    s <- sections[[i]]
    if (is.null(s$coords)) next
    sid <- unique(as.character(s$meta[[opt$section_col]]))[1]
    spe <- SpatialExperiment(assays = list(counts = as.matrix(s$counts)),
                             colData = DataFrame(s$meta),
                             spatialCoords = s$coords)
    spe <- nnSVG(spe, n_neighbors = 10)
    df <- as.data.frame(rowData(spe))
    df$gene <- rownames(df)
    df$section_id <- sid
    all_res[[sid]] <- df
  }
  if (length(all_res) == 0) return(NULL)
  out <- do.call(rbind, all_res)
  write.csv(out, file.path(out_dir, "nnsvg_single_slice.csv"), row.names = FALSE)
  if ("padj" %in% colnames(out)) sum(out$padj < fdr, na.rm = TRUE) else NA_integer_
}

# --- 5. DESpace / DESpace2 --------------------------------------------------
run_despace <- function(sections, case_label, fdr) {
  if (!have_pkg("DESpace")) {
    message("DESpace not installed; skipping (see Bioconductor DESpace2).")
    return(NULL)
  }
  message("DESpace stub: construct SpatialExperiment list, cluster domains ",
          "(e.g. BayesSpace), then DESpace_test().")
  # Intended call (requires a domain label column, e.g. spatial.cluster):
  #   spe_list <- ...
  #   res <- DESpace_test(spe = spe, spatial_cluster = "spatial.cluster",
  #                       verbose = TRUE)
  #   write.csv(res$gene_results, file.path(out_dir, "despace.csv"))
  NULL
}

# --- 6. Other SOTA stubs (explicitly guarded) -------------------------------
run_other <- function(name, sections, case_label, fdr) {
  if (!have_pkg(required[[name]][1])) {
    message(name, " not installed; skipping.")
    return(NULL)
  }
  message(name, " is installed. Wire its constructor to `sections` here ",
          "(see docs/DATASETS_AND_BASELINES.md).")
  NULL
}

# --- dispatch ---------------------------------------------------------------
sections_obj <- read_cohort(opt$cohort)
sections <- lapply(sections_obj, extract_section)
modules <- trimws(strsplit(opt$modules, ",")[[1]])
cat("Modules:", paste(modules, collapse = ", "), "\n")
cat("Sections:", length(sections), "\n\n")

results <- list()
for (m in modules) {
  cat("== ", m, " ==\n", sep = "")
  res <- tryCatch({
    switch(m,
      deseq2    = run_deseq2(sections, opt$case_label, opt$fdr),
      edger     = run_edger(sections, opt$case_label, opt$fdr),
      sparkx    = run_sparkx(sections, opt$fdr),
      nnsvg     = run_nnsvg(sections, opt$fdr),
      despace   = run_despace(sections, opt$case_label, opt$fdr),
      spade     = run_other("spade", sections, opt$case_label, opt$fdr),
      tessera   = run_other("tessera", sections, opt$case_label, opt$fdr),
      stcompare = run_other("stcompare", sections, opt$case_label, opt$fdr),
      celina    = run_other("celina", sections, opt$case_label, opt$fdr),
      { message("Unknown module: ", m); NULL }
    )
  }, error = function(e) {
    message("Module ", m, " failed: ", conditionMessage(e))
    NULL
  })
  results[[m]] <- res
}

summary_df <- data.frame(
  module = names(results),
  n_significant = vapply(results, function(x) {
    if (is.null(x) || length(x) == 0) NA_integer_ else as.integer(x[[1]])
  }, integer(1)),
  row.names = NULL
)
write.csv(summary_df, file.path(out_dir, "r_baseline_summary.csv"),
          row.names = FALSE)
cat("\n")
print(summary_df, row.names = FALSE)
cat("\nFinished:", format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"), "\n")
