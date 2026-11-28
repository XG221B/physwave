# Official DESpace2 on the same integer matrix used for the Python analysis.
suppressPackageStartupMessages({
  library(DESpace)
  library(SpatialExperiment)
  library(jsonlite)
})
args <- commandArgs(trailingOnly=TRUE)
folder <- args[1]
items <- fromJSON(args[2], simplifyVector=FALSE)
domains <- strsplit(args[4], ",", fixed=TRUE)[[1]]
obs <- read.csv(file.path(folder, "spots.csv"))
genes <- readLines(file.path(folder, "genes.txt"), warn=FALSE)
spot_names <- paste0("s", seq_len(nrow(obs)))
xy <- as.matrix(obs[, c("x","y")])
rownames(xy) <- spot_names
meta <- DataFrame(sample_id=factor(obs$patient), condition=factor(obs$condition), row.names=spot_names)
version <- as.character(packageVersion("DESpace"))
out <- lapply(items, function(item) {
  path <- file.path(folder,item$file)
  hash <- digest::digest(file=path, algo="sha256")
  stopifnot(identical(hash,item$sha256), file.size(path)==4*length(genes)*nrow(obs))
  cache <- file.path(args[5], paste0(hash, ".json"))
  if (file.exists(cache)) {
    saved <- fromJSON(cache, simplifyVector=FALSE)
    if (identical(saved$sha256,hash) && identical(saved$version,version) &&
        identical(saved$r_version,R.version.string) && identical(names(saved$p),domains))
      return(saved)
  }
  vec <- readBin(path, integer(), n=length(genes)*nrow(obs), size=4, endian="little")
  mat <- matrix(as.numeric(vec), nrow=length(genes), dimnames=list(genes,spot_names))
  spe <- SpatialExperiment(assays=list(counts=mat), colData=meta, spatialCoords=xy)
  ps <- list()
  for (d in domains) {
    spe$region <- factor(obs[[paste0("domain",d)]])
    invisible(capture.output(
      res <- suppressMessages(DESpace::dsp_test(spe, cluster_col="region", sample_col="sample_id",
            condition_col="condition", test="QLF", filter_gene=FALSE, filter_cluster=FALSE, verbose=FALSE))
    ))
    test <- match(genes[seq_len(12)], res$gene_id)
    stopifnot(!anyNA(test), !anyDuplicated(res$gene_id), all(is.finite(res$PValue[test])))
    ps[[d]] <- as.numeric(res$PValue[test])
  }
  answer <- list(file=item$file, sha256=hash, version=version, r_version=R.version.string, p=ps)
  writeLines(toJSON(answer, auto_unbox=TRUE, digits=NA), paste0(cache,".partial"))
  if (!file.rename(paste0(cache,".partial"), cache)) stop("Cannot save fit for ",item$file)
  answer
})
writeLines(toJSON(list(version=as.character(packageVersion("DESpace")),r_version=R.version.string,
                       results=out), auto_unbox=TRUE, digits=NA),args[3])
