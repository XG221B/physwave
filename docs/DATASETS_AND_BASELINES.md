# PhysWave Public Benchmark Cohorts & SOTA Baselines Plan

## Hardware Envelope & Storage Policy
- CPU: Intel Core i5-13500HX (14 cores / 20 threads)
- RAM: 15.7 GB (strict budget: peak RAM < 10 GB)
- This document records the original cohort shortlist and comparator plan. The executed analyses and sample counts are in the [revision summary](V2_UPGRADE_SUMMARY.md).
- Staging uses `data/raw/` and `data/processed/` relative to the checkout. The staging scripts accept `PHYSWAVE_ROOT` as an override.

## Primary Multi-Sample Public Cohorts (4 Platforms)
1. **AD Cross-Cohort Replication Pair (Visium, Week-1 Priority)**
   - `GSE220442` (Chen 2022, *Acta Neuropathol Commun*): 10x Visium 55 µm, 3 AD vs 3 Control human MTG (~1–3 GB).
   - `Visium_SPG_AD` (Kwon 2023, *GEN Biotechnol*): 10x Visium + pTau/Aβ IF, 3 AD donors (7 slides) vs 1 Control donor (3 slides), 38,115 spots (<1 GB), via `LieberInstitute/Visium_SPG_AD` / Globus / spatialLIBD.
2. **Single-Cell Composition Deconfounding Validation (CosMx)**
   - `GSE346380`: NanoString CosMx SMI lung. The deposited slide comprises 24 fields grouped into six blocks. Clinical labels and independent donor identities were unavailable. The block comparison is descriptive.
3. **Clinical Responder Endpoint (TNBC Neoadjuvant Chemotherapy)**
   - `GSE348499` (Yan 2026, *Nature*): The executed comparison uses compact Xenium 5K counts and coordinates for 44 TNBC patients with observed treatment response.
4. **Cross-Platform & Scale Generalization (Xenium / Stereo-seq)**
   - `GSE311609` (Bilous 2026, *Nat Methods*): Xenium Breast vs NSCLC — subset 6–8 slides, cell-by-gene + coordinates only (no OME-TIFF).
   - `STDS0000056` (Wei 2022, *Science*): Six Stereo-seq axolotl sections from two injury time points. The SS2 and FP2 chip serials both correspond to 500 nm between adjacent DNA nanoballs. The registered cell coordinates preserve native grid distances. [ARTISTA data](https://db.cngb.org/stomics/artista/download/) · [Manufacturer chip table](https://github.com/STOmics/geftools/blob/91998d84dd7a2f311304aca7f44122512bce8eae/utils.cpp#L245-L263) · [Section-level checks](../results/stereoseq_stds0000056_calibration.json)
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
