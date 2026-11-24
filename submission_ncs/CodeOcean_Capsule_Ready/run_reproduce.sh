#!/usr/bin/env bash
set -euo pipefail
mkdir -p /capsule/results /capsule/figures
echo "[1/3] Running 65-test PhysWave algebraic & calibration verification suite..."
pytest -v
echo "[2/3] Reproducing HF-nugget (p=2) negative-binomial ablation (results/sim_nugget_debias_ablation.json)..."
python scripts/run_nugget_debias_ablation.py
echo "[3/3] Rendering Supplementary Figure S1..."
python figures/make_figs1_nugget_ablation.py
echo "Capsule verification complete."
