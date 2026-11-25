# PhysWave v2.0 Upgrade Summary (`v2-upgrade` Branch)

Generated: 2026-11-25 (kept strictly isolated on branch `v2-upgrade`; submitted v0.1.0 `NATCOMPUTSCI-26-5100` on `main` is untouched).

## 1. Real Bioconductor R 4.6.2 SOTA External Comparator Benchmarks
Installed R 4.6.2 (`D:\R\R-4.6.2\bin\x64\Rscript.exe`) with Bioconductor 3.23 binary packages (`edgeR 4.10.7`, `limma 3.68.5`, `DESeq2 1.52.0`, `DESpace 2.4.1`, `nnSVG 1.16.1`, `SpatialExperiment 1.22.0`).
- Scripts: `scripts/run_v2_r_sota_benchmark.py`, `scripts/run_v2_r_sota_baselines.R`
- Strict RFC-8259 JSON Output: `results/v2_r_sota_benchmark.json`

### Head-to-Head NB Simulation (`DESpace2` [`DESpace::dsp_test` QLF, 100 cohorts/scenario = 500 cohorts] vs. `PhysWave HF-nugget p=2`, 10v10, matched RNG streams)
- Full 500-cohort script & output: `scripts/run_v2_despace2_full_ablation.py`, `results/v2_despace2_full_ablation.json`

| Scenario | Official `DESpace2` (100 cohorts, 4 spatial domains) | `PhysWave HF-nugget p=2` (200 cohorts, clustering-free) |
|---|---|---|
| Strict Null (nominal $p\le 0.05$) | 5.08% ± 0.61% | 4.79% (linear) / 4.63% (measured `log1p`) |
| Pure Mean Shift (eff=1.25, nominal $p\le 0.05$) | 4.25% ± 1.07% | 5.13% (linear) / 5.88% (measured `log1p`) |
| Pure Composition Shift (eff=1.25, nominal $p\le 0.05$) | 5.25% ± 1.08% | 4.00% (linear) / 4.88% (measured `log1p`) |
| Micro-Scale Aggregation (40 µm, eff=0.5, BH-FDR $\le 0.05$ TPR) | **0.50% ± 0.35%** (nominal 6.75%) | **29.63%** (linear) / **28.88%** (measured `log1p`; AUROC 0.883) |
| Macro-to-Boundary Redistribution (eff=0.5, BH-FDR $\le 0.05$ TPR) | **0.50% ± 0.35%** (nominal 4.00%) | **45.63%** (linear) / **48.38%** (measured `log1p`; loc. 100.0%) |

## 3. Measured-Library & Variance-Stabilizing Normalization Ablation (1,000 NB Cohorts)
- Script & strict JSON output: `scripts/run_v2_normalization_ablation.py`, `results/v2_normalization_ablation.json`
- Design: 10v10 patients (2 serial sections/patient, 200 cohorts × 5 scenarios, 200-gene realistic library with ~10,204 mean counts/site and 76.1% background genes).
- **Key Findings**:
  - Real-cohort `measured log1p(CP10K) + HF-nugget (p=2)` maintains strict-null calibration (`4.63%`), suppresses strong NB mean shift (`5.88%` vs. `9.75%` for raw `E_adj`), controls pure composition shift (`4.88%` / `4.50%` at SD 0% / 5%), retains strong micro-scale power (`28.88%` BH TPR, AUROC `0.883`, 40 µm loc. `93.25%`) and boundary power (`48.38%` BH TPR, AUROC `0.934`, `100.00%` loc. vs. `0.25%` acquisition-edge control), and reduces 40 µm local heteroscedastic RMS bias by **~88%** relative to linear CP10K (`~54%` reduction with Anscombe VST at equivalent power: `28.25%` micro TPR, `48.88%` boundary TPR).

### Real-Cohort Bioconductor R Benchmarks
- **Human AD Visium (`GSE220442`, 6 donors, 25,293 spots, 2,512 genes)**:
  - `DESpace2` (`dsp_test`, author cortical layers): `21.78 s`, `0` FDR<0.05 (`3` nominal `p<0.05`), Spearman vs. PhysWave $\rho = -0.0089$ ($p = 0.656$).
  - `DESeq2 1.52.0`: `1.80 s`, `16` FDR<0.05, Spearman vs. PhysWave $\rho = -0.0051$ ($p = 0.800$).
  - `edgeR 4.10.7` (QLF): `0.56 s`, `0` FDR<0.05, Spearman vs. PhysWave $\rho = -0.0146$ ($p = 0.464$).
  - `nnSVG 1.16.1` (single-slice `1_1`, 4,225 spots, 50 HVGs, 1 CPU thread): `113.08 s` (`2.262 s/gene`, ~`2,262 s` = 37.7 min for 1,000 genes; 50/50 SVGs), compared to PhysWave's `1.62 s` for 4,000 nodes × 1,000 genes on 1 CPU thread (**>1,390× speedup**).
- **Stereo-seq Axolotl Regeneration (`STDS0000056`, exact 6 sections, 2,000 genes)**:
  - `edgeR 4.10.7` (QLF): `1,215 / 2,000` (60.75%) FDR<0.05 (`0.72 s`).
  - `DESeq2 1.52.0`: `1,374 / 2,000` (68.70%) FDR<0.05 (`1.53 s`).
- **Full 44-Patient Xenium TNBC (`GSE348499`, 25 pCR vs 19 RD, 5,001 genes)**:
  - `edgeR 4.10.7` (QLF): `7 / 5,001` FDR<0.05 (`4.11 s`).
  - `DESeq2 1.52.0`: `13 / 5,001` FDR<0.05 (`5.40 s`).

## 2. Full 44-Patient Xenium 5K TNBC Cohort (3,251,882 Single Cells)
- Staging script & manifest: `scripts/stage_gse348499_full44.py`, `results/v2_gse348499_full44_manifest.json`
- Analysis script & outputs: `scripts/run_v2_xenium_full44.py`, `results/v2_xenium_full44_summary.json`, `results/v2_xenium_full44_physwave.json`
- **Scale & Memory**: **3,251,882 input cells** (`3,250,599` in `161,924` positive-library `50 µm` tiles; `968,848,560` transcripts) across **44 patients (25 pCR vs 19 RD)** processed end-to-end on laptop CPU in **`771.54 s`** (12.9 min) with peak RSS **`0.984 GiB`** (`< 1 GiB`).
- **Composition Proxy Invariance (`N=44`)**: Rank-6 NMF vs. 6-compartment (13-gene) marker concordance Spearman $\rho = 0.9959 / 0.9895 / 0.9842$ (energy at 150/400/1,000 µm) and $0.9979 / 0.9894 / 0.9498$ (boundary). Four-marker epithelial subset (`37` slides: 20 pCR, 17 RD) boundary concordance $\rho = 0.9285 / 0.9256 / 0.9265$.
- **Calibration & Full-Cohort LOPO Reality Check**:
  - `0 / 2,000` BH-FDR < 0.05 genes in both PhysWave (energy & boundary, randomization & EB) and in-script pseudobulk eBayes.
  - Strictly nested 44-patient LOPO ROC-AUC (1,999 in-fold permutations): `pseudobulk_k10 = 0.6105` ($p=0.1975$), `spatial_k20 = 0.6042` ($p=0.1600$), `combined_k20 = 0.5789` ($p=0.2380$, paired $\Delta\mathrm{AUC} = -0.0189$, 95% CI $[-0.1853, +0.1474]$, two-sided $p=0.8222$).
  - **Key Scientific Takeaway for v2.0 / Revision**: Demonstrates sub-1 GiB scalability to **3.25 million single cells**, confirms strict false-discovery control on a real weak-signal clinical cohort, and transparently documents that the 12-patient subset's numerical LOPO AUC (`0.833`, Holm $p=0.234$) reflects small-sample variance rather than generalizable single-modality pCR prediction across all 44 biopsies.
