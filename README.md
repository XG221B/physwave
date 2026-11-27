# PhysWave (v0.2.0)

**Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts**

- **Author**: Chaohao Liu (Independent Researcher, Suzhou, China)
- **ORCID**: [0009-0003-4341-2494](https://orcid.org/0009-0003-4341-2494)
- **Contact**: `chaohao221@163.com`
- **License**: MIT License ([LICENSE](LICENSE))

## Overview

`PhysWave` is a lightweight, alignment-free, clustering-free, CPU-efficient Python framework for patient-replicated statistical inference of **multi-scale differential spatial remodeling** across unaligned, geometrically heterogeneous spatial transcriptomics cohorts. Benchmarked across simulated cohorts, official Bioconductor R comparators (`DESpace2`, `nnSVG`, `edgeR`, `DESeq2`), and five public cohorts totaling **3.87 million** cells and spots across four platforms (10x Visium, Visium CytAssist, 10x Xenium 5K [44 patients / 3.25M cells under 0.99 GiB RAM], Stereo-seq, and CosMx SMI).

### Key Methodological Advances
1. **Physical-Unit Finite-Volume Diffusion Operator** ($L = M^{-1/2} S M^{-1/2}$, units $\mu\mathrm{m}^{-2}$) with no-flux tissue/hole boundaries and wavelength-indexed bandpass wavelets ($h_m(\lambda) = e t_m \lambda e^{-t_m \lambda}$) evaluated via a shared Chebyshev polynomial recurrence ($O(K|E|)$, no eigendecomposition).
2. **Exact Band-Space Composition Decomposition**: Orthogonal projection onto filtered composition bases $U_m = \mathrm{orth}(F_m C)$, giving exact additivity $E_m^{\mathrm{tot}} = E_m^{\mathrm{comp}} + E_m^{\mathrm{adj}}$ and linear invariance $E_m^{\mathrm{adj}}(y + C\beta) = E_m^{\mathrm{adj}}(y)$ on the retained SVD subspace ($\mathrm{rcond}=10^{-10}$).
3. **Spectral High-Frequency Nugget Debiasing ($p=2$)**: Mitigates negative-binomial mean--variance confounding inside the same Chebyshev recurrence (zero extra sparse matrix multiplications) alongside closed-form finite-population spatial permutation moments.
4. **Patient-Replicated Inference & Biological Boundary Contrast ($D_\partial$)**: Strict replicate-level exact randomization tests paired with Smyth empirical Bayes moderation, fine-vs-coarse scale contrasts, and area-normalized biological interface contrasts excluding acquisition edges.

## Quickstart & Verification

```bash
pip install -e ".[viz,dev]"
python examples/quickstart_physwave.py
pytest -v
```

- The [runnable example](examples/quickstart_physwave.py) simulates eight patients, analyzes two sections per patient, and prints gene-level omnibus randomization tests with BH-adjusted q-values.
- **Automated Verification**: 65 unit, algebraic, invariance, and calibration tests (`tests/`).
- **HF-Nugget Ablation Reproduction**: `python scripts/run_nugget_debias_ablation.py`
- **Primary Simulation & CPU Scaling Suite**: `python scripts/run_sim_benchmark.py`
- **Containerized Capsule**: See `submission_ncs/CodeOcean_Capsule_Ready/` (`Dockerfile`, exact pinned `requirements.txt`, `run_reproduce.sh`).
- **Interactive Companion Explorer**: Open `frontend/index.html` via any local static server (e.g., `python -m http.server`) to explore multi-scale cohort outputs interactively.

## Repository Layout
- `src/physwave/` — Core Python package (`AnnData`-compatible, CPU-only)
- `tests/` — 65 automated algebraic, physical calibration, and statistical verification tests
- `scripts/` — Data staging, simulation benchmarks, baselines, and real-cohort analysis runners
- `results/` — Machine-readable JSON outputs and dataset SHA-256 manifest (`dataset_manifest.json`)
- `figures/` — Figure generation scripts and rendered publication figures (PDF/SVG/PNG)
- `frontend/` — Zero-dependency interactive browser explorer
- `manuscript/` — LaTeX source, verified BibTeX bibliography, and compiled manuscript PDFs
- `submission_ncs/` — *Nature Computational Science* submission bundle and Code Ocean capsule
