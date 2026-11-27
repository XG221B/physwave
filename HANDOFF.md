# PhysWave Project Handoff Document (`HANDOFF.md`)

> **Purpose**: Self-contained technical handoff for future AI/human sessions to seamlessly continue **PhysWave** (revision, transfer, or v2.0 manuscript integration) from `E:\各种论文抽卡\PhysWave_NCS`.

---

## 1. Current Project & Submission Status
- **Project Name**: **PhysWave** — *Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts*
- **Author**: Chaohao Liu (`Independent Researcher, Suzhou, China`; ORCID: `0009-0003-4341-2494`; email: `chaohao221@163.com`)
- **Active Journal Submission**:
  - **Journal**: *Nature Computational Science* (Article, Traditional Subscription `$0 APC` track, Single-anonymised peer review, `In Review` preprint opted OUT, Code Ocean free capsule support opted IN)
  - **Manuscript Tracking Number**: **`NATCOMPUTSCI-26-5100`** (Submitted `2026-11-25`, status: `Manuscript under consideration`)
  - **Public Code Repository**: `https://github.com/XG221B/physwave` (MIT License, Release `v0.1.0`)
  - **Audit Status of Submitted v0.1.0**: Independent quantitative, code, JSON, and PDF audit passed **`7/7 PASS`** (65/65 `pytest`, 21/21 strict RFC-8259 JSONs, 0 TeX errors, 0.00 pt overfull across all 30 pages of Main + Supplementary + Cover Letter, 148-word Abstract <= 150 NCS limit, untitled Introduction, 22/22 verified references).
- **Git Branch Isolation Rule (CRITICAL)**:
  - **`main` (frozen)**: Exact snapshot matching submitted `NATCOMPUTSCI-26-5100` (`v0.1.0`). **Do NOT overwrite or force-push `main` while under review.**
  - **`v2-upgrade` (current checked-out branch)**: Now holds the **fully integrated v2.1 release** (`pyproject.toml` / `physwave 0.2.0`, 5 real cohorts totaling **3.87 million** cells/spots including **Cohort 5 `GSE307534` [*Cancer Cell* 2026, 20 paired LUAD patients, 45 sections, 503,991 spots — 88 paired-randomization FDR<0.05 genes, 11 strict omnibus randomization genes including `MDK`, `SPP1`, `MX1` (250 µm non-DE), `ATF3` (1,400 µm non-DE), 11/11 missed by `DESpace2`]**, updated `manuscript/main.tex` & `supplementary.tex` + compiled PDFs, Figures 1–7 + Supplementary Figs. S1–S2, and strict RFC-8259 JSON outputs).

---

## 2. Environment & Post-Migration Setup Notes
The repository was migrated from `D:\physwave_paper` to `E:\各种论文抽卡\PhysWave_NCS` (10,477 files, 13.97 GB, byte- & SHA-256-verified).

- **Hardware**: Intel Core i5-13500HX (14 physical cores / 20 threads), 15.7 GiB RAM, Windows 11 x64, CPU-only.
- **Python Environment (MUST REBUILD `.venv` BEFORE RE-RUNNING SCRIPTS)**:
  - Windows virtualenvs hardcode creation paths (`D:\physwave_paper\.venv`). Before executing Python in the new directory, run:
    ```powershell
    Remove-Item -Recurse -Force .venv
    python -m venv --system-site-packages .venv
    .\.venv\Scripts\pip install -e . --no-deps
    ```
  - Tested versions: Python `3.13.14`, `numpy 2.5.3`, `scipy 1.18.1`, `pandas 3.0.6`, `anndata 0.13.4`, `statsmodels 0.15.0`, `scikit-learn 1.9.1`, `h5py 3.16.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `pytest 9.2.0`, `psutil 7.2.2`, `orjson 3.12.0`, `pyarrow 26.0.1`.
- **R / Bioconductor Environment**:
  - R `4.6.2` binary: `D:\R\R-4.6.2\bin\x64\Rscript.exe`
  - Project R library (copied inside repo): `E:\各种论文抽卡\PhysWave_NCS\.r_lib` (Bioconductor `3.23`: `edgeR 4.10.7`, `limma 3.68.5`, `DESeq2 1.52.0`, `DESpace 2.4.1`, `nnSVG 1.16.1`, `SpatialExperiment 1.22.0`).
- **LaTeX Compiler**: TeX Live 2026 at `D:\texlive\2026\bin\windows\pdflatex.exe` and `bibtex.exe`.
- **Path Note**: Several historical scripts in `scripts/` and `figures/` still contain `D:\physwave_paper` literals (while `figures/make_figs1_nugget_ablation.py` uses portable `Path(__file__).resolve().parent.parent`). Update hardcoded `D:\physwave_paper` paths to relative `Path(__file__).resolve().parent.parent` before re-running any legacy script from `E:\各种论文抽卡\PhysWave_NCS`.

---

## 3. Repository Layout
- `src/physwave/` — Core MIT-licensed Python package (10 modules: `schema`, `mesh`, `scales`, `filters`, `composition`, `moments`, `cohort`, `pathways`, `simulate`, `benchmark`; default `nugget_power=2`).
- `tests/` — 65 unit, algebraic invariance, exact moment, physical calibration, and HF-nugget tests (`pytest -q -p no:cacheprovider`).
- `results/` — Single source of truth (27 strict RFC-8259 JSONs: 21 v0.1.0 + 6 `v2_*.json` files, zero `NaN`/`Infinity`).
- `data/` — Staged public cohorts (`.gitignore`d):
  - `data/processed/GSE220442` & `data/derived/GSE220442_ready` (10x Visium human AD MTG, 3 AD vs 3 Ctrl, 25,293 spots)
  - `data/processed/GSE348499` (12-patient Xenium subset, 678,815 input cells) & `data/processed/GSE348499_full44` (**all 44 patients**, 25 pCR vs 19 RD, 3,251,882 input cells)
  - `data/processed/STDS0000056` (Stereo-seq axolotl regeneration, 3 × 2 DPI vs 3 × 15 DPI, 52,909 cells, 26 author cell types)
  - `data/processed/GSE346380` (CosMx SMI lung, 32,715 cells, 6 FOV blocks, descriptive/tiling sensitivity only)
- `figures/` — Publication figure scripts (`fig1`–`fig6`, `figs1`) + rendered PDF/SVG/PNG.
- `frontend/` — Zero-dependency interactive browser companion (`index.html`, `styles.css`, `app.js`).
- `manuscript/` — LaTeX source (`main.tex`, `supplementary.tex`, `references.bib`, `citation_audit.json`, submission guides for NCS and backup *Genome Research*).
- `submission_ncs/` — Complete submitted NCS bundle (`PhysWave_NCS_Manuscript.pdf`, `PhysWave_NCS_Supplementary_Information.pdf`, `Cover_Letter_NCS.pdf`, `source_tex/`, `figures/`, `CodeOcean_Capsule_Ready/`, checklists, `SNAPP_COPY_PASTE_SHEET.md`).
- `docs/` — `MATH_SPEC.md`, `DATASETS_AND_BASELINES.md`, `AUDIT_REPORT_2026-11-25.md`, `V2_UPGRADE_SUMMARY.md`, `AUTHOR_GUIDE_CN.md`.

---

## 4. Core Method & Verified Baseline Results (v0.1.0)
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

## 5. Completed Post-Submission v2.0 Upgrades (Already on `v2-upgrade` Branch)
All raw outputs are verified strict RFC-8259 JSONs in `results/` (summarized in `docs/V2_UPGRADE_SUMMARY.md`):

1. **Official Bioconductor R 4.6.2 SOTA Benchmarks** (`results/v2_r_sota_benchmark.json`, `results/v2_despace2_full_ablation.json`):
   - **500-cohort `DESpace2` (`DESpace 2.4.1::dsp_test`, QLF) vs. `PhysWave (p=2)` (100 cohorts × 5 NB scenarios)**:
     - Strict null `5.08% ± 0.61%`, pure mean shift `4.25% ± 1.07%`, pure composition shift `5.25% ± 1.08%`;
     - **Micro-scale aggregation (40 µm)**: `DESpace2` BH TPR **`0.50% ± 0.35%`** vs. `PhysWave (p=2)` **`29.63%`** (**>57× higher**);
     - **Macro-to-boundary redistribution**: `DESpace2` BH TPR **`0.50% ± 0.35%`** vs. `PhysWave D_partial (p=2)` **`45.63%`** (**>90× higher**).
   - **Real `nnSVG 1.16.1` single-thread speed**: `113.08 s` for 50 HVGs on 4,225 spots (~`2,262 s` = 37.7 min for 1,000 genes) vs. PhysWave `1.62 s` for 4,000 nodes × 1,000 genes (**>1,390× faster**).
   - **Real `edgeR 4.10.7` & `DESeq2 1.52.0`**: AD Visium (`0` / `16` FDR<0.05; $\rho = -0.015 / -0.005$ vs. PhysWave; `DESpace2` `0` FDR, $\rho = -0.009$); Stereo-seq exact 6 sections (`1,215` / `1,374` of 2,000 genes FDR<0.05); Xenium full 44 patients (`7` / `13` of 5,001 genes FDR<0.05).
2. **Full 44-Patient Xenium 5K TNBC Cohort (3,251,882 Single Cells)** (`results/v2_xenium_full44_summary.json`, `results/v2_gse348499_full44_manifest.json`):
   - All **44 patients (25 pCR vs 19 RD; 3,251,882 input cells; 3,250,599 in positive-library tiles; 968.8M transcripts)** processed in **`771.54 s`** with peak RSS **`0.984 GiB < 1 GiB`**.
   - NMF-6 vs. 13-gene marker concordance: $\rho = 0.996 / 0.990 / 0.984$ (energy) and `0.998 / 0.989 / 0.950` (boundary).
   - **Crucial reality check**: `0 / 2,000` BH-FDR `<0.05` discoveries in PhysWave (calibrated under weak clinical signal); 44-patient nested LOPO AUC = `0.6105` (`pseudobulk_k10`), `0.6042` (`spatial_k20`), `0.5789` (`combined_k20`; paired $\Delta\mathrm{AUC} = -0.0189$, 95% CI `[-0.185, +0.147]`, $p=0.822$), proving the v0.1.0 12-patient subset AUC (`0.833`, Holm `p=0.234`) was small-sample variance.
3. **Measured-Library & Variance-Stabilizing Normalization Ablation (1,000 NB Cohorts)** (`results/v2_normalization_ablation.json`):
   - Realistic 200-gene measured library (~10,204 counts/site, 76.1% background): exact real-cohort pipeline **`measured log1p(CP10K) + HF-nugget (p=2)`** achieves strict null **`4.63%`**, pure mean shift **`5.88%`** (vs. `9.75%` raw `E_adj`), composition shift **`4.88% / 4.50%`**, micro-scale BH TPR **`28.88%`** (AUROC `0.883`, loc. `93.25%`), boundary BH TPR **`48.38%`** (AUROC `0.934`, loc. **`100.00%`** vs. `0.25%` acquisition-edge), and reduces 40 µm local heteroscedastic RMS bias by **~88%** vs. linear CP10K (`~54%` with Anscombe VST).

---

## 6. Playbook for Next Conversations
1. **If *Nature Computational Science* invites Revision (Major/Minor)**:
   - Integrate the completed `v2-upgrade` results (`DESpace2`/`DESeq2`/`edgeR`/`nnSVG`, full 44-patient 3.25M-cell Xenium honestly replacing the 12-patient LOPO claim, and the measured-library/VST ablation) into `manuscript/main.tex`, `supplementary.tex`, and updated figures.
   - If reviewers request a **high-signal, large-$N$ ($N\ge 10\text{v}10$) positive real cohort with independent histology** yielding genome-wide exact-randomization BH-FDR `<0.05` discoveries, stage one public paired tumor-vs-normal or pathology-annotated Visium/Xenium cohort as Cohort 5.
   - If Code Ocean staff contact the author, provide `submission_ncs/CodeOcean_Capsule_Ready/` (built from repo root) and test inside Linux Docker if available.
2. **If Desk-Rejected by NCS → Transfer to Backup Q1 ($0 APC Traditional Subscription)**:
   - Recommended targets: *Genome Research* (guide already in `manuscript/SUBMISSION_GUIDE_GENOME_RESEARCH.md`), *Bioinformatics*, *PLOS Computational Biology* (note fee waiver/OA vs subscription), or *Briefings in Bioinformatics*.
   - Merge `v2-upgrade` results FIRST before submitting to the next journal so the paper leads with real Bioconductor R SOTA benchmarks, 3.25M-cell scalability, and measured-library calibration.
3. **Mandatory Quality Gate Before Any New Submission**:
   - Run `pytest -q -p no:cacheprovider tests/` (must be 100% pass).
   - Verify all `results/*.json` pass strict RFC-8259 parsing (zero `NaN`/`Infinity`).
   - Verify `pdflatex` logs have `0` errors, `0` severe overfull hboxes, `0` undefined citations/refs, and Abstract within target journal word limit.
   - Run an independent read-only quantitative & typesetting audit (e.g., via Astra 6.2) to **PASS** before uploading.
