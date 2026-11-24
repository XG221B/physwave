# PhysWave Public Benchmark Cohorts & SOTA Baselines Plan

## Hardware Envelope & Storage Policy
- CPU: Intel Core i5-13500HX (14 cores / 20 threads)
- RAM: 15.7 GB (strict budget: peak RAM < 10 GB)
- Unified Workspace on D: Drive (**56.7 GB free**):
  - All code, data, results, figures, frontend, and manuscript live under `D:\physwave_paper\`
  - Raw downloads: `D:\physwave_paper\data\raw\`
  - Standardized `.h5ad` cohorts: `D:\physwave_paper\data\processed\`
  - Always inspect remote `Content-Length` / archive size before downloading and enforce a hard cap per cohort (total dataset budget <= 15 GB; never download TB-scale raw microscopy images).

## Primary Multi-Sample Public Cohorts (4 Platforms)
1. **AD Cross-Cohort Replication Pair (Visium, Week-1 Priority)**
   - `GSE220442` (Chen 2022, *Acta Neuropathol Commun*): 10x Visium 55 µm, 3 AD vs 3 Control human MTG (~1–3 GB).
   - `Visium_SPG_AD` (Kwon 2023, *GEN Biotechnol*): 10x Visium + pTau/Aβ IF, 3 AD donors (7 slides) vs 1 Control donor (3 slides), 38,115 spots (<1 GB), via `LieberInstitute/Visium_SPG_AD` / Globus / spatialLIBD.
2. **Single-Cell Composition Deconfounding Validation (CosMx)**
   - `GSE346380` (2026): NanoString CosMx SMI 960-plex, 3 LUAD vs 3 Normal lung (~2–6 GB). Verify supplementary files availability first.
3. **Clinical Responder Endpoint (TNBC Neoadjuvant Chemotherapy)**
   - `GSE348499` (Yan 2026, *Nature*): TNBC pCR responder vs non-responder — download **only compact Visium 55 µm count/coordinate subset** (never full TB Visium HD images!).
4. **Cross-Platform & Scale Generalization (Xenium / Stereo-seq)**
   - `GSE311609` (Bilous 2026, *Nat Methods*): Xenium Breast vs NSCLC — subset 6–8 slides, cell-by-gene + coordinates only (no OME-TIFF).
   - `STDS0000056` / `Wei22_example` (Wei 2022, *Science*): Stereo-seq axolotl telencephalon regeneration time series (<1 GB example subset).
5. **Fallback / Compact Method Sandbox**
   - `spatialLIBD` DLPFC (Maynard 2021, 12 Visium slides / 3 neurotypical donors, <1 GB processed) for physical scale calibration & donor-held-out null permutation benchmarks (never mislabeled as disease cohort).

## Required SOTA Baselines (Must Benchmark & Cite)
1. `DESpace` / `DESpace2` (*Bioinformatics* 2024 / 2026) — cluster/domain-level differential spatial patterns
2. `SPADE` (*Nucleic Acids Research* 2024) — alignment-free two-group GP SVG
3. `TESSERA` (bioRxiv 2026) — multi-sample spatial GLMM mean DE
4. `STcompare` (*Bioinformatics* 2026) — matched-structure differential spatial patterns
5. `Celina` (*Nat Commun* 2025) — single-slice cell-type-specific SVG
6. `SPARK-X` (*Genome Biol* 2021) — fast single-slice SVG
7. `nnSVG` (*Nat Commun* 2023) — nearest-neighbor GP single-slice SVG
8. `Squidpy Moran's I` (*Nat Methods* 2022) + patient-level multi-radius Moran/variogram direct comparator
9. `Pseudobulk DESeq2 / edgeR` (and Python PyDESeq2 / statsmodels NB-GLM equivalent) — mean DE negative control
