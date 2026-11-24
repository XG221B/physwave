# bioRxiv Preprint & *Nature Computational Science* Portal Submission Metadata

## 1. bioRxiv Preprint Fields (Optional Priority Deposit — Zero Endorsement Required)
- **Title**: Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts
- **Subject Area**: Bioinformatics (Secondary: Genomics / Computational Biology)
- **Article Type**: New Results
- **Author**: `Chaohao Liu` — Affiliation: `Independent Researcher, Suzhou, China` — E-mail: `chaohao221@163.com` — ORCID: `0009-0003-4341-2494` (`https://orcid.org/0009-0003-4341-2494`)
- **License**: CC-BY 4.0 (or CC-BY-NC-ND 4.0)
- **Abstract** (148 words — strictly within *Nature Computational Science* <= 150-word Article limit; paste verbatim from `manuscript/main.tex`):
  > Spatial transcriptomics is shifting from single slides to multi-patient cohorts, yet testing whether expression architecture reorganizes across unaligned, heterogeneous tissues remains challenging. Existing tools analyze single slides, require coordinate registration or cross-sample clustering, or test only mean expression. Here we present PhysWave, an alignment-free, clustering-free framework for patient-replicated inference of multi-scale differential spatial remodeling. PhysWave builds a finite-volume diffusion operator calibrated in inverse squared micrometres, evaluates wavelength-indexed bandpass wavelets via a shared Chebyshev recurrence without eigendecomposition, and projects filtered fields orthogonally onto composition bases within each band. Spectral high-frequency nugget debiasing mitigates negative-binomial mean–variance confounding without extra sparse products, alongside analytic permutation moments and biological boundary contrasts. Across 7,800 simulated cohorts and four platforms (789,732 input cells and spots), PhysWave achieves near-nominal 5% patient-level calibration in simulation, reveals a scale–composition trend, uncovers remodeling beyond mean shifts, and peaks under 0.88 GiB RAM across the three single-cell PhysWave runs.

## 2. Independent Researcher Pre-Submission Steps (5 Minutes Before Clicking Submit)
1. **Author metadata complete**: `Chaohao Liu`, `Independent Researcher, Suzhou, China`, ORCID `0009-0003-4341-2494`, e-mail `chaohao221@163.com`, and submission date `November 25, 2026` are filled and compiled into all `.tex` and `.pdf` files.
2. **Public GitHub release ready**: Live at `https://github.com/XG221B/physwave` (tag `v0.1.0`, MIT License). Optionally link GitHub → Zenodo (`https://zenodo.org/`) to mint an instant free DOI before or at revision.
3. **Upload to *Nature Computational Science* (Springer Nature SNAPP Portal)**:
   - Article Type: **Article** (Abstract <= 150 words; untitled Introduction).
   - Publishing Route (upon acceptance): select **Traditional Subscription ($0 APC)**.
   - Upload:
     - Main Manuscript: `submission_ncs/PhysWave_NCS_Manuscript.pdf` (+ LaTeX source bundle if requested at revision)
     - Supplementary Information: `submission_ncs/PhysWave_NCS_Supplementary_Information.pdf`
     - Cover Letter: `submission_ncs/Cover_Letter_NCS.pdf`
     - Code & Software Submission Checklist + Reporting Summary (copy answers from `submission_ncs/Nature_Code_Submission_Checklist.md` and `Nature_Reporting_Summary_Draft.md`)
     - Containerized Capsule (`submission_ncs/CodeOcean_Capsule_Ready/` built from the repository root context).
