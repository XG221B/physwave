# PhysWave Project Handoff Document (`HANDOFF.md`)

> **Purpose**: Self-contained technical handoff for future AI/human sessions to seamlessly continue **PhysWave** (revision, transfer, or v2.0 manuscript integration) from `E:\各种论文抽卡\PhysWave_NCS`.

---

## 1. Current Project & Submission Status
- **Project Name**: **PhysWave** — *Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts*
- **Author**: Chaohao Liu (`Independent Researcher, Suzhou, China`; ORCID: `0009-0003-4341-2494`; email: `chaohao221@163.com`)
- **Active Journal Submission (*Genome Research*)**:
  - **Journal**: *Genome Research* (Cold Spring Harbor Laboratory Press, Method Article, `bioRxiv` simultaneous deposit opted OUT)
  - **Manuscript Tracking Number**: **`GENOME/2026/283223`** (Submitted `2026-12-01`, status: `Manuscript Received`, Executive Editor: Hillary Sussman, Ph.D.)
  - **Submission Bundle**: `submission_genome_research/` (`PhysWave_GenomeResearch_Manuscript.pdf`, `PhysWave_GenomeResearch_Supplemental_Material.pdf`, `Cover_Letter_GenomeResearch.pdf`, `PhysWave_Supplemental_Code_v0.2.0.zip`)
- **NCS Submission (withdrawn)**:
  - **Journal**: *Nature Computational Science* (Article, Traditional Subscription `$0 APC` track, Single-anonymised peer review, `In Review` preprint opted OUT, Code Ocean free capsule support opted IN)
  - **Manuscript Tracking Number**: **`NATCOMPUTSCI-26-5100`** (Submitted `2026-11-25`; **withdrawn `2026-12-01`** at the authors' request, confirmed in writing by Assistant Editor Amanda Karmolinski. The submission can no longer be edited or reused as an active record.)
  - **Public Code Repository**: `https://github.com/XG221B/physwave` (MIT License, Release `v0.1.0`)
  - **Audit Status of Submitted v0.1.0**: Independent quantitative, code, JSON, and PDF audit passed **`7/7 PASS`** (65/65 `pytest`, 21/21 strict RFC-8259 JSONs, 0 TeX errors, 0.00 pt overfull across all 30 pages of Main + Supplementary + Cover Letter, 148-word Abstract <= 150 NCS limit, untitled Introduction, 22/22 verified references).
- **Git Branch Isolation Rule (CRITICAL)**:
  - **`main` (frozen)**: Exact snapshot matching the withdrawn `NATCOMPUTSCI-26-5100` submission (`v0.1.0`). The review-window reason for the freeze has lapsed with the withdrawal; keep `main` as the immutable submission record and cut any public release from a deliberate merge instead of rewriting it.
  - **`v2-upgrade`** contains the working post-submission analysis and PDFs. The current evidence, interpretation limits and reproduction commands are in [the revision summary](docs/V2_UPGRADE_SUMMARY.md).
  - The [lung follow-up protocol](docs/LUAD_EXTERNAL_VALIDATION.md) records patient eligibility, hospital/stage confounding and the post hoc fixed-footprint check. Supplementary Figure S3 and Tables S7–S8 report the additional patient evidence.


---

## 2. Environment & Post-Migration Setup Notes
The repository was migrated from `D:\physwave_paper` to `E:\各种论文抽卡\PhysWave_NCS` (10,477 files, 13.97 GB, byte- & SHA-256-verified).

- **Hardware**: Intel Core i5-13500HX (14 physical cores / 20 threads), 15.7 GiB RAM, Windows 11 x64, CPU-only.
- **Python environment.** The workspace virtual environment runs from the current E: directory. Use `.\.venv\Scripts\python.exe` for the analyses.
  - Tested versions: Python `3.13.14`, `numpy 2.5.3`, `scipy 1.18.1`, `pandas 3.0.6`, `anndata 0.13.4`, `statsmodels 0.15.0`, `scikit-learn 1.9.1`, `h5py 3.16.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `pytest 9.2.0`, `psutil 7.2.2`, `orjson 3.12.0`, `pyarrow 26.0.1`.
- **R / Bioconductor Environment**:
  - R `4.6.2` binary: `D:\R\R-4.6.2\bin\x64\Rscript.exe`
  - Project R library (copied inside repo): `E:\各种论文抽卡\PhysWave_NCS\.r_lib` (Bioconductor `3.23`: `edgeR 4.10.7`, `limma 3.68.5`, `DESeq2 1.52.0`, `DESpace 2.4.1`, `nnSVG 1.16.1`, `SpatialExperiment 1.22.0`).
- **LaTeX Compiler**: TeX Live 2026 at `D:\texlive\2026\bin\windows\pdflatex.exe` and `bibtex.exe`.
- The staging and baseline runners resolve data from the checkout or the `PHYSWAVE_ROOT` override. The AD driver invokes the same Python interpreter that launched it.

---

## 3. Repository Layout
- `src/physwave/` — Core MIT-licensed Python package (including `paired`, `cohort` and spectral operators; default `nugget_power=2`).
- `tests/` — Regression, algebraic invariance, exact moment, physical calibration and HF-nugget tests (`pytest -q -p no:cacheprovider`).
- `results/` — Measured JSON outputs plus the paired patient contrasts in `v2_cohort5_paired_effects.npz`.
- `data/` — Staged public cohorts (`.gitignore`d):
  - `data/processed/GSE220442` & `data/derived/GSE220442_ready` (10x Visium human AD MTG, 3 AD vs 3 Ctrl, 25,293 spots)
  - `data/processed/GSE348499` (12-patient Xenium subset, 678,815 input cells) & `data/processed/GSE348499_full44` (**all 44 patients**, 25 pCR vs 19 RD, 3,251,882 input cells)
  - `data/processed/STDS0000056` (Stereo-seq axolotl regeneration, 3 × 2 DPI vs 3 × 15 DPI, 52,909 cells, 26 author cell types)
  - `data/processed/GSE307534`, `GSE307534_MIA`, and `Takano2024` within `data/processed/` hold 45 discovery and 44 follow-up lung sections.
  - `data/processed/GSE346380` (CosMx SMI lung, 32,715 cells, 6 FOV blocks, descriptive/tiling sensitivity only)
- `figures/` — Publication figure scripts for Figures 1–6 and Supplementary Figures S1–S4, with rendered files.
- `frontend/` — Zero-dependency interactive browser companion (`index.html`, `styles.css`, `app.js`).
- `manuscript/` — LaTeX source (`main.tex`, `supplementary.tex`, `references.bib`, `citation_audit.json`, submission guides for NCS and backup *Genome Research*).
- `submission_ncs/` — Complete submitted NCS bundle (`PhysWave_NCS_Manuscript.pdf`, `PhysWave_NCS_Supplementary_Information.pdf`, `Cover_Letter_NCS.pdf`, `source_tex/`, `figures/`, `CodeOcean_Capsule_Ready/`, checklists, `SNAPP_COPY_PASTE_SHEET.md`).
- `docs/` — `MATH_SPEC.md`, `DATASETS_AND_BASELINES.md`, `AUDIT_REPORT_2026-11-25.md`, `V2_UPGRADE_SUMMARY.md`, `AUTHOR_GUIDE_CN.md`.

---

## 4. Historical results in the submission snapshot (v0.1.0)

The revision corrected the physical calibration for human Visium and axolotl Stereo-seq. The original PIDD1 scale contrast lost significance. Current cortex, lung and axolotl estimates are in [the calibrated revision results](docs/V2_UPGRADE_SUMMARY.md).
- **Method**: Physical-unit finite-volume diffusion operator $L = M^{-1/2} S M^{-1/2}$ ($\mu\mathrm{m}^{-2}$), wavelength-indexed bandpass wavelets $h_m(\lambda)=e t_m\lambda e^{-t_m\lambda}$ via shared Chebyshev recurrence ($O(K|E|)$, no eigendecomposition), exact band-space orthogonal composition split ($E_m^{\mathrm{tot}} = E_m^{\mathrm{comp}} + E_m^{\mathrm{adj}}$; linear invariance $<10^{-15}$ above `rcond=1e-10`), spectral high-frequency nugget debiasing (`p=2`, 0 extra CSR sparse matrix multiplications: `456/456` identical block products), closed-form spatial permutation moments, strict patient-replicated exact randomization + Smyth EB moderation, and biological interface contrast $D_\partial$ excluding acquisition edges.
- **Primary Simulations (7,800 cohorts + 1,200 HF-nugget NB ablation + 1,000 excess ablation)**:
  - Strict-null continuous-latent FPR at $\alpha=0.05$: PhysWave rand `5.1% / 5.3% / 6.3%` (5v5 / 10v10 / 20v20) vs. naive serial-section pooling `25.8% / 21.9% / 26.0%`.
  - Strong NB mean shift (10v10, eff=1.25): raw $E_{\mathrm{adj}}$ `95.13%` → `HF-nugget (p=2)` **`5.13%`**.
  - Pure composition shift (10v10 NB, 0% / 5% error): `p=2` **`4.00% / 5.25%`** (vs. unadjusted $E_{\mathrm{tot}}$ `99.25%`, unadjusted Moran `99.75%`).
  - Micro-scale aggregation (40 µm, eff=0.5, 10v10 NB): `p=2` BH TPR **`29.63%`** (AUROC `0.885`, 40 µm loc. `92.38%`) vs. patient multi-radius Moran `12.00%` (`2.47×`) and pseudobulk `0.25%`.
  - Macro-to-boundary redistribution (10v10 NB, eff=0.5): `p=2` $D_\partial$ BH TPR **`45.63%`** (AUROC `0.934`, attribution `99.88%`) vs. matched `p=2` acquisition-edge control **`0.50%`** (AUROC `0.515`, attribution `0%`).
  - Single-thread CPU scaling (50,000 nodes × 1,000 genes): `7.26 s` preprocess + `19.85 s` filter/moments, `264 MB` (`252 MiB`) peak RSS.
- **Four Real Platforms (789,732 input cells/spots; 789,430 in positive-library tiles)**:
  - Cross-platform scale–composition trend: median composition share $\le 1.5\%$ at `100–250 µm`, rising to `13.74%–59.38%` at `600–1,400 µm` (AD excitatory synaptic `72.41%`).
  - Deduplicated spot-level Wilcoxon call rates (unlabeled real cohorts): Visium `137/150` (`91.3%`), CosMx `291/300` (`97.0%`), Xenium `261/300` (`87.0%`), Stereo-seq `289/300` (`96.3%`).
  - AD Visium (`GSE220442`, 3v3): weak rank correlation with pseudobulk DE ($\rho=-0.012, p=0.547$), 106 exploratory nominal spatial candidates (`min BH q=0.755`).
  - Stereo-seq (`STDS0000056`, 3v3, 26 author cell types): **22 unique genes** (per-scale EB BH `<0.05` union; 19 unique / 23 pairs joint 6,000-test BH; 0 exact omnibus BH), led by `PIDD1` (`AMEX60DD004419`) and `PGAM2` (`AMEX60DD052945`).

---

## 5. Current revision

The post-submission revision rebuilds the simulation comparator from shared integer counts, measures two runtimes on one slice and reanalyzes the staged lung cohort with exhaustive paired inference. The within-patient effects, every simulated cohort's p-values and both languages' count hashes are retained. The current numbers and independent-review record are indexed in [the revision summary](docs/V2_UPGRADE_SUMMARY.md).

Past numerical comparisons that used clipped expression rates, slide-specific NMF component identities as shared domains, or extrapolated timings were superseded. For the original submission, retain the snapshot on the local main branch at 56ba3b7 and the submission_ncs bundle.

## 6. Reproduction and editorial follow-up

Use the commands in README.md to recompute the revision. Compile both documents from manuscript/ after regenerating the numerical fields. The four original public baselines and the originally submitted files are archived separately from this revision.

The journal portal and editorial correspondence determine the current submission status. The NCS submission (`NATCOMPUTSCI-26-5100`) was withdrawn on `2026-12-01` at the authors' request. The local analysis history records the version prepared for a possible revision. Publication charges for any transfer should be checked with the target journal.
