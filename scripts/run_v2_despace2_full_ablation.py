"""Expanded v2.0 Official Bioconductor DESpace2 (DESpace 2.4.1::dsp_test) 100-cohort NB Benchmark
across ALL 5 scenarios (including pure_composition_shift at 0% and 5% error) matching PhysWave Phase 2 RNG streams.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_sim_benchmark as rsb

RSCRIPT = Path(r"D:\R\R-4.6.2\bin\x64\Rscript.exe")
TMP_DIR = ROOT / "data" / "derived" / "v2_despace2_100_tmp"
OUT_JSON = ROOT / "results" / "v2_despace2_full_ablation.json"

R_RUNNER = r"""
.libPaths(c('D:/physwave_paper/.r_lib', .libPaths()))
suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
  library(jsonlite)
  library(SpatialExperiment)
  library(DESpace)
})
args <- commandArgs(trailingOnly = TRUE)
sim_root <- args[1]
out_json <- args[2]
manifest <- fromJSON(file.path(sim_root, 'sim_manifest.json'), simplifyVector = FALSE)

run_one <- function(cdir) {
  t0 <- proc.time()[['elapsed']]
  mat <- as(readMM(file.path(cdir, 'counts.mtx')), 'CsparseMatrix')
  rownames(mat) <- fread(file.path(cdir, 'genes.tsv'), header = FALSE)[[1]]
  colnames(mat) <- fread(file.path(cdir, 'spots.tsv'), header = FALSE)[[1]]
  obs <- fread(file.path(cdir, 'obs.csv'))
  obs <- obs[match(colnames(mat), obs$spot_id), ]
  spe <- SpatialExperiment(
    assays = list(counts = mat),
    colData = DataFrame(
      sample_id = factor(obs$sample_id),
      condition = factor(obs$condition),
      cluster_id = factor(obs$cluster_id),
      row.names = obs$spot_id
    ),
    spatialCoords = as.matrix(obs[, list(x, y)])
  )
  res <- suppressWarnings(suppressMessages(
    DESpace::dsp_test(
      spe, cluster_col = 'cluster_id', sample_col = 'sample_id',
      condition_col = 'condition', test = 'QLF',
      min_counts = 1, min_non_zero_spots = 1,
      filter_gene = FALSE, filter_cluster = TRUE, verbose = FALSE
    )
  ))
  wall <- proc.time()[['elapsed']] - t0
  gtab <- if (is.data.frame(res)) res else as.data.frame(res$gene_results)
  fdr_col <- intersect(c('FDR', 'fdr', 'padj'), colnames(gtab))[1]
  p_col <- intersect(c('PValue', 'pvalue', 'P.Value', 'p_val'), colnames(gtab))[1]
  gene_col <- intersect(c('gene_id', 'gene'), colnames(gtab))[1]
  gnames <- if (!is.na(gene_col)) as.character(gtab[[gene_col]]) else rownames(gtab)
  list(wall_seconds = round(wall, 4), genes = gnames,
       pvalue = as.numeric(gtab[[p_col]]), fdr = as.numeric(gtab[[fdr_col]]))
}

all_res <- list()
for (sc in names(manifest)) {
  items <- manifest[[sc]]
  cat(sprintf('[DESpace2] %s (%d cohorts)\n', sc, length(items)))
  rows <- vector('list', length(items))
  for (i in seq_along(items)) {
    it <- items[[i]]
    r <- tryCatch(run_one(file.path(sim_root, it$subdir)),
                  error = function(e) list(error = conditionMessage(e)))
    r$cohort_idx <- it$cohort_idx
    r$affected_genes <- it$affected_genes
    rows[[i]] <- r
  }
  all_res[[sc]] <- rows
}
writeLines(toJSON(list(
  r_version = R.version.string,
  despace_version = as.character(packageVersion('DESpace')),
  results = all_res
), auto_unbox = TRUE, pretty = FALSE, na = 'null'), out_json)
cat('[DESpace2] DONE:', out_json, '\n')
"""


def _write_sparse(out_dir: Path, counts_g_by_s: sparse.spmatrix, genes: list[str], obs_df: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sio.mmwrite(str(out_dir / "counts.mtx"), sparse.coo_matrix(counts_g_by_s))
    (out_dir / "genes.tsv").write_text("\n".join(genes) + "\n", encoding="utf-8")
    (out_dir / "spots.tsv").write_text("\n".join(obs_df["spot_id"].astype(str).tolist()) + "\n", encoding="utf-8")
    obs_df.to_csv(out_dir / "obs.csv", index=False)


def main(n_cohorts: int = 100) -> None:
    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    mesh, _, _, _, _, _ = rsb.geometry()
    xs, ys = mesh.coordinates.T
    mid_x, mid_y = float(np.median(xs)), float(np.median(ys))
    quads = np.array([f"Q{int(x >= mid_x) * 2 + int(y >= mid_y)}" for x, y in zip(xs, ys)])

    scenarios_spec = [
        ("strict_null", -1, 0.0),
        ("pure_mean_shift_1.25", 0, 1.25),
        ("pure_composition_shift_1.25", 1, 1.25),
        ("micro_scale_aggregation_0.5", 2, 0.5),
        ("macro_to_boundary_0.5", 3, 0.5),
    ]
    affected = [f"g{i:02d}" for i in range(rsb.NGENES // 3)]
    all_genes = [f"g{i:02d}" for i in range(rsb.NGENES)]
    eff_idx_map = {0.5: 0, 1.25: 1}
    cond = (np.arange(20) >= 10).astype(int)

    manifest = {}
    for sc_name, sc_idx, eff in scenarios_spec:
        items = []
        for rep in range(n_cohorts):
            if sc_idx < 0:
                field, assay_rng, *_ = rsb.streams(1, 10, rep)
                lat, _, _ = rsb.simulate(field, 10, "strict_null", 0.0)
            else:
                field, assay_rng, *_ = rsb.streams(2, 10, sc_idx, eff_idx_map[eff], rep)
                lat, _, _ = rsb.simulate(field, 10, rsb.SCENARIOS[sc_idx], eff)
            lat_sng = np.transpose(lat, (1, 0, 2))
            rates = np.exp(np.clip(lat_sng, -5.0, 5.0))
            expo = 20.0 * assay_rng.lognormal(0.0, 0.15, size=(lat_sng.shape[0], lat_sng.shape[1], 1))
            mu = rates * expo
            lam = assay_rng.gamma(30.0, mu / 30.0)
            counts = assay_rng.poisson(lam)
            n_sec, n_nodes, n_genes = counts.shape
            G_mat = counts.reshape(n_sec * n_nodes, n_genes).T
            obs_list = []
            for s in range(n_sec):
                pid = f"P{s // 2:02d}"
                c_lbl = "case" if cond[s // 2] == 1 else "control"
                for k in range(n_nodes):
                    obs_list.append((f"S{s:02d}_{k:03d}", pid, c_lbl, quads[k], xs[k], ys[k]))
            obs_df = pd.DataFrame(obs_list, columns=["spot_id", "sample_id", "condition", "cluster_id", "x", "y"])
            subdir = f"{sc_name}_rep{rep:03d}"
            _write_sparse(TMP_DIR / subdir, sparse.csc_matrix(G_mat, dtype=np.float64), all_genes, obs_df)
            items.append({"cohort_idx": rep, "subdir": subdir, "affected_genes": affected})
        manifest[sc_name] = items

    (TMP_DIR / "sim_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    r_script = TMP_DIR / "run_despace2_100.R"
    r_script.write_text(R_RUNNER, encoding="utf-8")
    raw_json = TMP_DIR / "despace2_100_raw.json"

    proc = subprocess.run([str(RSCRIPT), str(r_script), str(TMP_DIR), str(raw_json)],
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stdout[-1000:])
        print(proc.stderr[-1000:])
        raise RuntimeError(f"R failed: {proc.returncode}")

    raw = json.loads(raw_json.read_text(encoding="utf-8"))
    summary = {}
    for sc_name, rows in raw["results"].items():
        nom, tpr, fdr_list, walls = [], [], [], []
        for row in rows:
            if "error" in row:
                continue
            walls.append(float(row["wall_seconds"]))
            genes = row["genes"]
            pvals = np.array([np.nan if v is None else float(v) for v in row["pvalue"]])
            fdrs = np.array([np.nan if v is None else float(v) for v in row["fdr"]])
            aff = set(row["affected_genes"])
            is_aff = np.array([g in aff for g in genes])
            if sc_name == "strict_null":
                nom.append(float(np.nanmean(pvals <= 0.05)))
                tpr.append(float(np.nanmean(fdrs <= 0.05)))
            else:
                nom.append(float(np.nanmean(pvals[is_aff] <= 0.05)))
                tpr.append(float(np.nanmean(fdrs[is_aff] <= 0.05)))
                called = np.isfinite(fdrs) & (fdrs <= 0.05)
                r_cnt = int(called.sum())
                v_cnt = int((called & (~is_aff)).sum())
                fdr_list.append(v_cnt / max(r_cnt, 1))
        n_ok = len(nom)
        summary[sc_name] = {
            "n_cohorts_ok": n_ok,
            "nominal_call_rate_p05": float(np.mean(nom)),
            "nominal_mc_se": float(np.std(nom, ddof=1) / np.sqrt(n_ok)) if n_ok > 1 else None,
            "bh_tpr_fdr05": float(np.mean(tpr)),
            "bh_tpr_mc_se": float(np.std(tpr, ddof=1) / np.sqrt(n_ok)) if n_ok > 1 else None,
            "actual_bh_fdr": float(np.mean(fdr_list)) if fdr_list else None,
            "mean_wall_seconds": float(np.mean(walls)),
        }

    out = {
        "r_version": raw["r_version"],
        "despace_version": raw["despace_version"],
        "n_cohorts_per_scenario": n_cohorts,
        "design": "10v10 patients, 2 serial sections/patient, 4 spatial quadrant domains, DESpace::dsp_test(test='QLF')",
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "scenarios": summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("SAVED:", OUT_JSON)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(100)
