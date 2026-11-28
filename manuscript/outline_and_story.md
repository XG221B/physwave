# PhysWave Manuscript Outline & Data-Binding Plan

> Historical planning outline. Proposed datasets, comparisons and depositions below predate implementation. Current findings and data availability are in the manuscript and the revision evidence summary.

**Target Primary Venue ($0 APC Hybrid Q1)**: *Genome Research* / *Nature Computational Science* / *Biostatistics* (Preprint first on **bioRxiv** as Independent Researcher with ORCID).

**Working Title**:
> **PhysWave: Alignment-Free, Composition-Deconfounded Multi-Scale Statistical Inference of Differential Spatial Remodeling in Multi-Sample Spatial Transcriptomics Cohorts**

---

## Strict Scientific & Integrity Rules
1. **Zero Fabricated Numbers**: Every number, sample size, p-value, FDR, AUC, runtime, and RAM metric in the manuscript MUST be programmatically pulled from `D:\physwave_paper\results\*.json`.
2. **Zero Fabricated Citations**: Every BibTeX entry in `manuscript/references.bib` MUST be verified against Crossref / PubMed API before drafting final prose.
3. **Explicit Scope & Limitations**: Clearly distinguish exact finite-sample randomization guarantees from observational covariate-adjusted models; clearly report failure modes (e.g., ultra-small 3v3 cohorts, sub-footprint wavelengths, group-confounded platforms).
4. **Transparent AI Disclosure**: Include a dedicated Methods/Acknowledgements statement documenting AI-assisted software engineering and manuscript editing, with full human verification and open-source reproducibility on GitHub + Zenodo.

---

## Section-by-Section Architecture

### Abstract (~200–250 words)
- Gap: Clinical spatial transcriptomics (ST) has transitioned from single slides to multi-patient cohorts, yet existing tools either test single slides (`SPARK-X`, `nnSVG`, `Celina`), require coordinate matching across structurally homologous tissues (`STcompare`, `PASTE2`), rely on brittle cross-sample clustering (`DESpace2`), or test mean expression rather than spatial organization (`TESSERA`, pseudobulk).
- Innovation: `PhysWave` formulates a physical-unit finite-volume diffusion operator ($L = M^{-1/2}SM^{-1/2}$, $\mu\mathrm{m}^{-2}$), Chebyshev bandpass wavelets parameterized by physical wavelength $\ell_m$, exact band-space orthogonal composition decomposition ($E^{\mathrm{tot}}_m = E^{\mathrm{comp}}_m + E^{\mathrm{adj}}_m$), closed-form finite-population permutation calibration, and strict patient-replicated statistical inference (plus dedicated boundary-vs-interior testing $D_{\partial,m}$).
- Key Results (bound to `results/`): Simulation calibration/power vs. 9 baselines; cross-cohort AD replication (`GSE220442` & `Visium_SPG_AD`); single-cell CosMx LUAD composition deconfounding (`GSE346380`); TNBC clinical response (`GSE348499`); Xenium/Stereo-seq scaling on standard 16 GB CPU hardware.

### 1. Introduction
- Rise of multi-patient clinical ST cohorts with non-homologous tissue geometries (tumors, neurodegeneration, regeneration).
- Taxonomy of ST differential tasks (**Figure 1a**): Mean DE → Single-slice SVG → Domain/Aligned DSP → **Alignment-free Multi-scale Differential Spatial Remodeling**.
- Why naive spectral graphs fail across slides (dimensionless degree normalization erases physical length scales; naive pre-regression leaves post-filter cross-terms; spot-level tests suffer catastrophic pseudo-replication).
- Summary of `PhysWave` contributions & CPU-only scalability.

### 2. Results
- **2.1 Overview of PhysWave & Exact Mathematical Guarantees** → **Figure 1**
  - Physical diffusion operator, wavelength calibration, exact orthogonal decomposition $E^{\mathrm{adj}}_m(y + C\beta) = E^{\mathrm{adj}}_m(y)$, exact analytic permutation moments (verified against exhaustive $n!$ enumeration), patient-level randomization & Empirical Bayes inference.
- **2.2 Simulation Benchmarks: Type-I Error Control, Power, Deconfounding & CPU Scaling** → **Figure 2** (`results/sim_benchmark.json`)
  - Strict Null (5,000 independent cohorts across 5v5–30v30, shared spatial structure + repeated sections): empirical FPR with binomial CI, $\lambda_{\mathrm{GC}}$, vs. pseudo-replicated failure.
  - 4 Alternative Scenarios: Pure Mean Shift (latent invariance + Poisson debiased count check), Pure Composition Shift (zero leakage in exact fixture + sensitivity under noisy deconvolution), Micro-Scale Aggregation Shift (fine-vs-coarse wavelength localization), Macro-to-Boundary Redistribution ($D_{\partial,m}$ localization).
  - Direct comparisons against 9 SOTA baselines (`SPADE`, `DESpace2`, `TESSERA`, `STcompare`, `Celina`, `SPARK-X`, `nnSVG`, patient-level multi-radius Moran/Variogram, Pseudobulk DE).
  - CPU runtime & peak RAM scaling (Visium → 50,000-cell imaging slide on 16 GB laptop).
- **2.3 Cross-Cohort Replication in Alzheimer's Disease & Pathology Proximity** → **Figure 3** (`results/ad_cohorts.json`)
  - `GSE220442` (3 AD vs 3 Control) ↔ `Visium_SPG_AD` (3 AD donors/7 slides vs 1 Control/3 slides): Jaccard overlap, rank correlation, pTau/Aβ plaque proximity remodeling, representative spatial maps.
- **2.4 Single-Cell Resolution Composition Deconfounding in Lung Adenocarcinoma** → **Figure 4** (`results/cosmx_luad.json`)
  - `GSE346380` (CosMx 960-plex): Total vs. Composition-associated vs. Intrinsic Adjusted energy tracks; separating immune infiltration abundance from genuine tumor-stroma boundary spatial remodeling.
- **2.5 Clinical Endpoint Discovery in TNBC Neoadjuvant Chemotherapy** → **Figure 5** (`results/tnbc_pcr.json`)
  - `GSE348499` (Visium subset, pCR responder vs non-responder): Mean-invariant spatial remodeling biomarkers missed by pseudobulk DE, pathway spatial fields, pCR prediction AUC.
- **2.6 Cross-Platform Generalization, Longitudinal Regeneration & Interactive Explorer** → **Figure 6** (`results/cross_platform.json`)
  - Xenium (`GSE311609`) & Stereo-seq (`Wei22_example`), sensitivity/ablation analyses, interactive web explorer showcase.

### 3. Discussion
- Scientific implications of scale-resolved spatial remodeling in clinical cohorts.
- Honest boundaries & limitations (causal vs. observational composition attribution, tiny sample resolution limits $\binom{10}{5}=252$, sub-footprint resolution limits, panel missingness, non-exchangeable platform confounding).
- Open-source availability (`pip install physwave`, Zenodo archive, interactive explorer).

### 4. Methods
- Direct prose translation of `docs/MATH_SPEC.md` (Sections 1–5) with full equations, algorithmic pseudocode, complexity analysis, preprocessing protocols per public cohort, and baseline execution details.

### 5. Data & Code Availability + AI Disclosure + References
