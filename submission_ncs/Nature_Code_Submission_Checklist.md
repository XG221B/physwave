# Nature Portfolio Code and Software Submission Checklist (Pre-Filled Draft)

**Manuscript Title**: Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts  
**Software Name**: `PhysWave` (v0.1.0)  
**Target Journal**: *Nature Computational Science*  

---

## 1. Software Availability & Licensing
- **Repository**: Public GitHub repository (`https://github.com/XG221B/physwave`, release `v0.1.0`), with permanent Zenodo archival upon publication.
- **License**: MIT License (standalone `LICENSE` file in repository root; OSI-approved permissive open-source license).
- **Executable Capsule**: Containerized capsule (`submission_ncs/CodeOcean_Capsule_Ready/Dockerfile`, pinned `requirements.txt`, and `run_reproduce.sh`) prepared for Linux Docker / Code Ocean execution during peer review (build from repository root context so `src/`, `tests/`, and `scripts/` are copied cleanly; Linux execution not yet run inside Docker on this Windows host, with `winreg` guarded for cross-platform compatibility).

## 2. System Requirements & Dependencies
- **Operating Systems**: Cross-platform Python package (tested natively on Windows 11 x64; portable to Linux/macOS via standard Python wheels and provided Linux `Dockerfile`).
- **Python Version**: Python >= 3.10 (benchmarked on Python 3.13.14).
- **Core Runtime Dependencies** (`pyproject.toml`): `numpy>=1.26` (2.5.3), `scipy>=1.12` (1.18.1), `pandas>=2.1` (3.0.6), `anndata>=0.10` (0.13.4), `statsmodels>=0.14` (0.15.0), `scikit-learn>=1.4` (1.9.1), `h5py>=3.10`, plus `psutil` / `orjson` / `pyarrow` for cohort runners and memory profiling (exact versions pinned in `submission_ncs/CodeOcean_Capsule_Ready/requirements.txt`).
- **Optional Dependencies**: `viz` extra (`matplotlib>=3.8`, `seaborn>=0.13`) for figure generation; `dev` extra (`pytest>=8.0`) for automated testing.
- **Non-Standard Hardware**: **None required.** CPU-only execution verified on a consumer laptop CPU (Intel Core i5-13500HX, 14 physical cores / 20 threads, 15.7 GiB [16.86 GB] RAM; single-process peak RSS 264 MB [252 MiB] for 50,000 spatial nodes × 1,000 genes; 0.354–0.879 GiB across the three single-cell cohort PhysWave runs).

## 3. Installation Guide & Demo
- **Installation**: `pip install -e .` (or `pip install -e ".[viz,dev]"` for figures and tests; clean-environment installation timing depends on wheel cache and network speed).
- **Automated Verification Suite**: `pytest -v` executes 65 unit, algebraic, and calibration tests (65 passed, 0 failed in 13.52 s on Intel i5-13500HX).
- **Demo & Reproduction**:
  - `python scripts/run_sim_benchmark.py` reproduces the 7,800 primary simulated cohorts (3,000 strict null + 4,800 alternatives), explorer demo, and CPU scaling JSONs (`results/sim_null_calibration.json`, `results/sim_scenarios.json`, `results/sim_explorer_demo.json`, `results/cpu_scaling.json`; ~5 min wall time on 14-core CPU; peak process-tree RSS 1.07 GiB).
  - `python scripts/run_nugget_debias_ablation.py` reproduces the 1,200-cohort (6 conditions × 200 cohorts) HF-nugget NB ablation (`results/sim_nugget_debias_ablation.json`; ~12–14 s).
  - `python scripts/run_nb_excess_ablation.py` reproduces the separate 1,000-cohort NB excess-energy ablation (`results/sim_nb_excess_ablation.json`).
  - `python scripts/run_real_cohort.py` runs patient-replicated `PhysWave` on any standardized `.h5ad` spatial cohort and exports JSONs readable directly by the zero-dependency companion viewer `frontend/index.html`.

## 4. Pseudocode, Seeds, and Reproducibility
- All stochastic operations (Hutch++ trace sketches, Monte Carlo patient permutations above exact enumeration threshold, synthetic cohort generation) accept explicit deterministic integer seeds (benchmark scripts use `seed=20261124`; individual library API functions expose documented default seeds and probe/draw counts, with 96 Hutch++ probes passed explicitly in real-cohort runners).
- All 35 public dataset files (3.77 GB total) were downloaded via project staging scripts (`scripts/data_router.py`, `scripts/verify_and_stage_cohorts.py`, and `scripts/stage_additional_cohorts.py`) with verified byte counts and SHA256 checksums archived in `results/dataset_manifest.json`.
