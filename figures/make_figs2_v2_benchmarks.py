"""Generate Supplementary Figure S2 (v2.0): Official Bioconductor R SOTA Benchmarks & Measured-Library/VST Ablation.
Reads 100% real measured JSON outputs from results/v2_despace2_full_ablation.json, results/v2_r_sota_benchmark.json,
results/v2_normalization_ablation.json, and results/cpu_scaling.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def _get_norm(recs: list[dict], scenario: str, method: str, metric: str, channel: str = "energy", noise: float = 0.0) -> float:
    for r in recs:
        if (
            r.get("scenario") == scenario
            and r.get("method") == method
            and r.get("channel") == channel
            and abs(r.get("proportion_noise_sd", 0.0) - noise) < 1e-6
        ):
            return float(r["metrics"][metric])
    raise KeyError(f"Missing {scenario}/{channel}/{method}/{metric}")


def main() -> None:
    apply_pub_style()
    dsp = json.loads((RES_DIR / "v2_despace2_full_ablation.json").read_text(encoding="utf-8"))
    rsota = json.loads((RES_DIR / "v2_r_sota_benchmark.json").read_text(encoding="utf-8"))
    norm = json.loads((RES_DIR / "v2_normalization_ablation.json").read_text(encoding="utf-8"))
    cpu = json.loads((RES_DIR / "cpu_scaling.json").read_text(encoding="utf-8"))
    nrecs = norm["results"]

    fig = plt.figure(figsize=(7.8, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.35, 1.0], hspace=0.48, wspace=0.35)

    # --- Panel A: Official R DESpace2 (500 cohorts) vs PhysWave p=2 (linear & measured log1p) ---
    ax_a = fig.add_subplot(gs[0, :])
    scens = [
        ("Strict null\n(p≤0.05)",
         dsp["scenarios"]["strict_null"]["nominal_call_rate_p05"] * 100.0,
         _get_norm(nrecs, "strict_null", "known_exposure_linear", "nominal_call_rate") * 100.0,
         _get_norm(nrecs, "strict_null", "measured_log1p_cp10k", "nominal_call_rate") * 100.0),
        ("Mean shift 1.25\n(p≤0.05)",
         dsp["scenarios"]["pure_mean_shift_1.25"]["nominal_call_rate_p05"] * 100.0,
         _get_norm(nrecs, "pure_mean_shift", "known_exposure_linear", "nominal_call_rate") * 100.0,
         _get_norm(nrecs, "pure_mean_shift", "measured_log1p_cp10k", "nominal_call_rate") * 100.0),
        ("Comp. shift 1.25\n(p≤0.05)",
         dsp["scenarios"]["pure_composition_shift_1.25"]["nominal_call_rate_p05"] * 100.0,
         _get_norm(nrecs, "pure_composition_shift", "known_exposure_linear", "nominal_call_rate") * 100.0,
         _get_norm(nrecs, "pure_composition_shift", "measured_log1p_cp10k", "nominal_call_rate") * 100.0),
        ("Micro 40 µm\n(BH TPR)",
         dsp["scenarios"]["micro_scale_aggregation_0.5"]["bh_tpr_fdr05"] * 100.0,
         _get_norm(nrecs, "micro_scale_aggregation", "known_exposure_linear", "tpr") * 100.0,
         _get_norm(nrecs, "micro_scale_aggregation", "measured_log1p_cp10k", "tpr") * 100.0),
        ("Boundary D∂\n(BH TPR)",
         dsp["scenarios"]["macro_to_boundary_0.5"]["bh_tpr_fdr05"] * 100.0,
         _get_norm(nrecs, "macro_to_boundary_redistribution", "known_exposure_linear", "tpr", channel="biological") * 100.0,
         _get_norm(nrecs, "macro_to_boundary_redistribution", "measured_log1p_cp10k", "tpr", channel="biological") * 100.0),
    ]
    xa = np.arange(len(scens))
    wa = 0.25
    v_dsp = [s[1] for s in scens]
    v_lin = [s[2] for s in scens]
    v_log = [s[3] for s in scens]

    ax_a.bar(xa - wa, v_dsp, width=wa, color=PALETTE["comp"], label="Official DESpace2 (R 4.6.2, 4 domains)")
    ax_a.bar(xa, v_lin, width=wa, color=PALETTE["physwave"], label="PhysWave p=2 (known-exposure linear)")
    ax_a.bar(xa + wa, v_log, width=wa, color=PALETTE["adj"], label="PhysWave p=2 (measured log1p CP10K)")
    ax_a.axhline(5.0, color="#111827", ls="--", lw=0.8, label="Nominal 5%")
    for i in [3, 4]:
        ax_a.text(i - wa, v_dsp[i] + 1.2, f"{v_dsp[i]:.1f}%", ha="center", fontsize=5.6, color=PALETTE["comp"], fontweight="bold")
        ax_a.text(i, v_lin[i] + 1.2, f"{v_lin[i]:.1f}%", ha="center", fontsize=5.6, color=PALETTE["physwave"], fontweight="bold")
        ax_a.text(i + wa, v_log[i] + 1.2, f"{v_log[i]:.1f}%", ha="center", fontsize=5.6, color=PALETTE["adj"], fontweight="bold")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([s[0] for s in scens], fontsize=6.6)
    ax_a.set_ylabel("Call rate / BH-FDR TPR (%)")
    ax_a.set_ylim(0, 62)
    ax_a.set_title("a   Head-to-head NB simulation: official Bioconductor DESpace2 vs. PhysWave p=2 (10v10)", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper left", ncol=2, fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel B: 1,000-Cohort Measured-Library & VST Normalization Ablation ---
    ax_b = fig.add_subplot(gs[1, 0])
    pipes = [
        ("known_exposure_linear", "Known\nlinear"),
        ("measured_cp10k_linear", "Meas.\nCP10K"),
        ("measured_log1p_cp10k", "Meas.\nlog1p"),
        ("measured_anscombe_vst", "Anscombe\nVST"),
        ("measured_log1p_raw_E_adj", "log1p\n(raw E_adj)"),
    ]
    xb = np.arange(len(pipes))
    wb = 0.25
    mean_fpr = [_get_norm(nrecs, "pure_mean_shift", k, "nominal_call_rate") * 100.0 for k, _ in pipes]
    micro_tpr = [_get_norm(nrecs, "micro_scale_aggregation", k, "tpr") * 100.0 for k, _ in pipes]
    bound_tpr = [_get_norm(nrecs, "macro_to_boundary_redistribution", k, "tpr", channel="biological") * 100.0 for k, _ in pipes]

    ax_b.bar(xb - wb, mean_fpr, width=wb, color=PALETTE["case"], label="Mean shift 1.25 FPR (p≤0.05)")
    ax_b.bar(xb, micro_tpr, width=wb, color=PALETTE["physwave"], label="Micro 40 µm BH TPR")
    ax_b.bar(xb + wb, bound_tpr, width=wb, color=PALETTE["boundary"], label="Boundary D∂ BH TPR")
    ax_b.axhline(5.0, color="#111827", ls="--", lw=0.8)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in pipes], fontsize=6.1)
    ax_b.set_ylabel("Percentage (%)")
    ax_b.set_ylim(0, 88)
    ax_b.set_title("b   Measured-library & VST ablation (1,000 NB cohorts)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper left", fontsize=5.3, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Single-Thread Speed Comparison (Official R nnSVG vs PhysWave) ---
    ax_c = fig.add_subplot(gs[1, 1])
    nnsvg_1000 = rsota["ad_gse220442"]["nnSVG_single_section"]["extrapolated_1000_genes_seconds"]
    # Find 4,000-node PhysWave timing (preprocess + filter/moments)
    pw_4k = next(r for r in cpu["results"] if r["nodes"] == 4000)
    pw_total = pw_4k["median_preprocessing_seconds"] + pw_4k["median_filtering_and_moments_seconds"]
    speedup = nnsvg_1000 / pw_total

    xc = np.arange(2)
    vals_c = [pw_total, nnsvg_1000]
    cols_c = [PALETTE["physwave"], PALETTE["case"]]
    ax_c.bar(xc, vals_c, width=0.46, color=cols_c, edgecolor="white")
    ax_c.set_yscale("log")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["PhysWave\n(4,000 nodes,\n1,000 genes)", "Official nnSVG\n(4,225 spots,\n1,000 genes*)"], fontsize=6.2)
    ax_c.set_ylabel("Single-thread wall time (s, log)")
    ax_c.set_ylim(0.5, 9000)
    ax_c.text(0, pw_total * 1.35, f"{pw_total:.2f} s", ha="center", fontsize=6.4, fontweight="bold", color=PALETTE["physwave"])
    ax_c.text(1, nnsvg_1000 * 1.25, f"{nnsvg_1000:,.0f} s\n({speedup:,.0f}× slower)", ha="center", fontsize=6.0, fontweight="bold", color=PALETTE["case"])
    ax_c.set_title("c   Single-thread speed (1k genes)", loc="left", fontsize=8.3)

    save_figure(fig, str(OUT_DIR / "figs2_v2_benchmarks"))
    plt.close(fig)
    print("FIGS2_V2_SAVED:", OUT_DIR / "figs2_v2_benchmarks.png", f"pw_4k={pw_total:.2f}s speedup={speedup:.0f}x")


if __name__ == "__main__":
    main()
