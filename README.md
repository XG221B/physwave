# PhysWave (v0.2.0)

**Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts**

- **Author**: Chaohao Liu (Independent Researcher, Suzhou, China)
- **ORCID**: [0009-0003-4341-2494](https://orcid.org/0009-0003-4341-2494)
- **Contact**: `chaohao221@163.com`
- **License**: MIT License ([LICENSE](LICENSE))

## Overview

`PhysWave` is a lightweight, alignment-free, clustering-free, CPU-efficient Python framework for patient-replicated statistical inference of **multi-scale differential spatial remodeling** across unaligned, geometrically heterogeneous spatial transcriptomics cohorts. Benchmarked across simulated cohorts, official Bioconductor R comparators (`DESpace2`, `nnSVG`, `edgeR`, `DESeq2`), and five public cohorts totaling **3.87 million** cells and spots across four platform families (Visium including CytAssist, Xenium 5K, Stereo-seq and CosMx SMI). The 44-patient Xenium analysis processed 3.25 million cells with 0.984 GiB peak process memory.

### Key Methodological Advances
1. **Physical-Unit Finite-Volume Diffusion Operator** ($L = M^{-1/2} S M^{-1/2}$, units $\mu\mathrm{m}^{-2}$) with no-flux tissue/hole boundaries and wavelength-indexed bandpass wavelets ($h_m(\lambda) = e t_m \lambda e^{-t_m \lambda}$) evaluated via a shared Chebyshev polynomial recurrence ($O(K|E|)$, no eigendecomposition).
2. **Exact Band-Space Composition Decomposition**: Orthogonal projection onto filtered composition bases $U_m = \mathrm{orth}(F_m C)$, giving exact additivity $E_m^{\mathrm{tot}} = E_m^{\mathrm{comp}} + E_m^{\mathrm{adj}}$ and linear invariance $E_m^{\mathrm{adj}}(y + C\beta) = E_m^{\mathrm{adj}}(y)$ on the retained SVD subspace ($\mathrm{rcond}=10^{-10}$).
3. **Spectral High-Frequency Nugget Debiasing ($p=2$)**: Mitigates negative-binomial mean--variance confounding inside the same Chebyshev recurrence (zero extra sparse matrix multiplications) alongside closed-form finite-population spatial permutation moments.
4. **Patient-Replicated Inference & Biological Boundary Contrast ($D_\partial$)**: Patient-level randomization (exhaustive or Monte Carlo) and within-patient sign flips, with Smyth empirical Bayes moderation, fine-vs-coarse scale contrasts, and area-normalized biological interface contrasts excluding acquisition edges.

## Quickstart & Verification

```bash
pip install -e ".[viz,dev]"
python examples/quickstart_physwave.py
pytest -v
```

- The [runnable example](examples/quickstart_physwave.py) simulates eight patients, analyzes two sections per patient, and prints gene-level omnibus randomization tests with BH-adjusted q-values.
- **Automated Verification**: Unit, algebraic, invariance, and calibration tests (`tests/`).
- **HF-Nugget Ablation Reproduction**: `python scripts/run_nugget_debias_ablation.py`
- **Primary Simulation & CPU Scaling Suite**: `python scripts/run_sim_benchmark.py`
- **Containerized Capsule**: See `submission_ncs/CodeOcean_Capsule_Ready/` (`Dockerfile`, exact pinned `requirements.txt`, `run_reproduce.sh`).
- **Interactive Companion Explorer**: Open `frontend/index.html` via any local static server (e.g., `python -m http.server`) to explore multi-scale cohort outputs interactively.

## Reproducing the local revision

The public baseline and the current working revision have separate release histories. The paired lung cohort uses one within-patient contrast per gene and band. Repeated sections are averaged within each stage. Across-band and band-specific BH families are reported separately.

With the public cohorts staged and the R dependencies installed, run these commands from the repository root. Rscript is resolved from RSCRIPT, PATH or the Windows R registry. The simulation writes small resumable fit records and removes them after successful aggregation.

~~~shell
python scripts/run_v2_despace2_full_ablation.py
python scripts/run_v2_despace16_strict_null.py
python scripts/run_v2_r_sota_benchmark.py
python scripts/run_v2_cohort5_luad_gse307534.py
python scripts/run_v2_cohort5_enrichment.py
python scripts/export_v2_lung_tests.py
python scripts/verify_v2_evidence.py
python scripts/render_v2_evidence.py
python figures/make_fig6_luad_progression.py
python figures/make_fig6_crossplatform.py
python figures/make_figs2_v2_benchmarks.py
~~~

See the [revision evidence summary](docs/V2_UPGRADE_SUMMARY.md) for the benchmark design, source files and limitations. Both PDFs draw their numerical fields from the measured JSON outputs and the complete paired lung test table. The 16-domain global-null sensitivity uses the original 100 strict-null cohorts. The lung table reports invasive-minus-pre-invasive mean energy, paired statistics, exact probabilities and separate BH corrections for each wavelength, the omnibus test and the fine-minus-coarse contrast.

## Repository Layout
- `src/physwave/` — Core Python package (`AnnData`-compatible, CPU-only)
- `tests/` — Automated algebraic, physical calibration, and statistical verification tests
- `scripts/` — Data staging, simulation benchmarks, baselines, and real-cohort analysis runners
- `results/` — Machine-readable JSON outputs and dataset SHA-256 manifest (`dataset_manifest.json`)
- `figures/` — Figure generation scripts and rendered publication figures (PDF/SVG/PNG)
- `frontend/` — Zero-dependency interactive browser explorer
- `manuscript/` — LaTeX source, verified BibTeX bibliography, and compiled manuscript PDFs
- `submission_ncs/` — *Nature Computational Science* submission bundle and Code Ocean capsule
