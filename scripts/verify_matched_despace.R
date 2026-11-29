# Independent audit: gene counts arrive as plain text, ordered by site then section.
# Derive the study design from the geometry; do not read the production manifests.
suppressPackageStartupMessages({library(DESpace); library(SpatialExperiment); library(data.table); library(jsonlite)})
folder <- commandArgs(trailingOnly=TRUE)[1]
xy <- as.matrix(read.csv(file.path(folder, "sites.csv")))
genes <- c(sprintf("g%02d", 0:11), sprintf("bg%03d", 0:187))
section <- rep(0:39, nrow(xy))
patient <- section %/% 2L
all_xy <- xy[rep(seq_len(nrow(xy)), each=40), , drop=FALSE]
ids <- paste0("audit_",seq_along(patient))
rownames(all_xy) <- ids
meta <- DataFrame(patient=factor(sprintf("P%02d", patient)),
                  stage=factor(ifelse(patient < 10, "control", "case")), row.names=ids)
audited <- list()
for (file in list.files(folder, pattern="\\.tsv$", full.names=TRUE)) {
  scenario <- sub("\\.tsv$","", basename(file))
  mat <- t(as.matrix(fread(file, header=FALSE)))
  dimnames(mat) <- list(genes, ids)
  spe <- SpatialExperiment(assays=list(counts=mat), colData=meta, spatialCoords=all_xy)
  grids <- if (scenario %in% c("strict_null","micro_scale_aggregation","macro_to_boundary_redistribution",
                                "domain_interaction_control")) c(2,4) else 2
  fits <- list()
  for (k in grids) {
    bins <- apply(all_xy,2,function(z) findInterval(z, quantile(unique(z),seq_len(k-1)/k)))
    spe$domain <- factor(k*bins[,1] + bins[,2])
    invisible(capture.output(res <- suppressMessages(DESpace::dsp_test(
      spe, cluster_col="domain", sample_col="patient", condition_col="stage", test="QLF",
      filter_gene=FALSE, filter_cluster=FALSE, verbose=FALSE))))
    fits[[as.character(k*k)]] <- res$PValue[match(genes[1:12], res$gene_id)]
    # The primary design retained all fixed domains. Check the package defaults
    # on the same observations and compare by gene ID in case of reordering.
    invisible(capture.output(defaults <- suppressMessages(DESpace::dsp_test(
      spe, cluster_col="domain", sample_col="patient", condition_col="stage", test="QLF",
      verbose=FALSE))))
    default_p <- defaults$PValue[match(genes[1:12], defaults$gene_id)]
    stopifnot(identical(default_p, fits[[as.character(k*k)]]))
  }
  audited[[scenario]] <- fits
}
writeLines(toJSON(audited, digits=NA, auto_unbox=TRUE),file.path(folder,"audit.json"))
