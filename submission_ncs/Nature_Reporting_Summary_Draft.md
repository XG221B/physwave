# Nature Portfolio Reporting Summary (Pre-Filled Draft)

**Manuscript Title**: Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts  
**Target Journal**: *Nature Computational Science*  

---

## Statistical Design & Reproducibility
- **Experimental / Replication Units**: Replicate-level inference treats each independent biological unit in a cohort as one replicate (`1 unit = 1 observation`), explicitly forbidding spot-level or serial-section pseudo-replication (benchmarked separately as a negative comparator). Exact cohort replication units are:
  - `GSE220442` (10x Visium AD): **6 human donors** (3 AD vs. 3 Control).
  - `GSE348499` (10x Xenium 5K TNBC): **12 patients** (first 6 pCR vs. first 6 RD in GEO metadata order from the 44-patient series).
  - `STDS0000056` (Stereo-seq axolotl regeneration): **6 tissue sections** (3 at 2 DPI vs. 3 at 15 DPI).
  - `GSE346380` (CosMx SMI lung): **6 spatial FOV blocks** (24 FOVs from a single unannotated merged GEO slide; donor identity unverified, LUAD/Normal labels inferred from expression markers, which introduces circularity if testing the same markers; analyzed strictly as a descriptive scale-share and tiling-sensitivity cohort).
  - Multiple eligible serial sections per patient are averaged with equal weights (primary); although the package also supports random-intercept modeling, none of the four primary real-cohort tables display secondary random-intercept results.
- **Exact Tests & Multiplicity**:
  - Small balanced cohorts enumerate all $\binom{N}{N_1}$ exact patient assignments (two-sided balanced floors: $2/20=0.10$ for 3v3; $2/924=0.00216$ for 6v6; $2/252=0.00794$ for 5v5); larger cohorts use 1,999 Monte Carlo draws with valid $+1$ correction.
  - Empirical Bayes variance moderation (Smyth/limma) is reported alongside exact patient randomization, with Benjamini–Hochberg FDR and Holm family-wise error adjustment across prespecified gene/band families (exact per-band vs. joint vs. omnibus families are distinguished explicitly in the text and Supplementary Table S3).
- **Simulation Replication**:
  - Primary Strict Null calibration: **1,000 independent continuous-latent cohorts** per cohort size (5v5, 10v10, 20v20; 3,000 total null cohorts; raw $E_{\mathrm{adj}}$ on one prespecified gene per cohort), reporting empirical FPR at $\alpha \in \{0.01, 0.05, 0.10\}$ with 95% Wilson binomial CIs.
  - Primary Alternative scenarios (4,800 cohorts), HF-nugget NB ablation (1,200 cohorts across 6 NB conditions sharing seed streams), and NB excess ablation (1,000 cohorts): **200 cohorts** per condition, reporting Monte Carlo standard errors across cohort replicates.
- **Exclusion Criteria**: Out-of-tissue spots (`in_tissue == False`) are excluded; in `GSE220442`, all 25,293 `in_tissue == True` spots (including 245 `Noise`-labeled spots modeled as a stratum in $C$) are retained. In single-cell imaging platforms, cells falling in zero-library physical tiles are excluded (302 cells in Xenium, leaving 678,513 of 678,815 input cells in positive-library tiles). Disconnected graph components failing the geometry-only wavelength eligibility rule ($\ell_m \ge 2\max(h, \text{footprint})$ and span $\ge \ell_m$) are excluded per band prior to group inference. Outer acquisition edges are excluded from biological boundary collar masks ($D_\partial$).

## Software & Code
- **Data Collection**: Secondary computational analysis of publicly deposited spatial transcriptomics datasets only; no new human/animal tissue collection or wet-lab experiments were performed.
- **Data Analysis**: Custom Python package `PhysWave v0.1.0` (`Python 3.13.14`, `numpy 2.5.3`, `scipy 1.18.1`, `anndata 0.13.4`, `pandas 3.0.6`, `statsmodels 0.15.0`, `scikit-learn 1.9.1`). Code, 65 automated tests (`pytest`), reproduction scripts, standalone MIT `LICENSE`, and containerized capsule are prepared for public release upon publication and provided directly for peer review.

## Data Availability
- All four analyzed spatial cohorts are public datasets with permanent accession numbers (all 35 downloaded files, byte sizes, URLs, and SHA256 checksums archived in `results/dataset_manifest.json`):
  - Human Alzheimer's Disease 10x Visium MTG (`GSE220442`, Chen et al. 2022)
  - Human TNBC 10x Xenium 5K (`GSE348499`, Yan et al. 2026)
  - Axolotl telencephalon regeneration Stereo-seq (`STDS0000056` / `CNP0002068`, Wei et al. 2022)
  - Human lung CosMx SMI (`GSE346380`, NCBI GEO)

## Ethics & Generative AI Disclosure
- **Ethics**: Secondary analysis exclusively of publicly available, de-identified datasets; human IRB approvals and animal ethics approvals are documented in the respective original publications (`GSE220442`, `GSE348499`, `STDS0000056`, `GSE346380`) and must be verified against those source studies by the submitting author. Author identity, competing interests, and single-submission compliance remain the sole responsibility of the submitting author.
- **Generative AI Use**: AI coding and writing assistants were used for software implementation, automated test generation, and language editing under human direction. Quantitative outputs, SHA256 data checksums, and bibliographic records (21 Crossref DOIs + Holm 1979 `JSTOR:4615733`) were checked programmatically against deterministic scripts and source metadata.
