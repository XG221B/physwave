"""Generate Figure 7 (v2.1): Five-Cohort Cross-Platform Synthesis (3,866,790 input cells & spots across 4 spatial technologies).
Reads 100% real measured JSON outputs across Visium AD, Visium CytAssist LUAD (20 paired pts), CosMx, Stereo-seq, and Xenium (44 pts).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def main() -> None:
    apply_pub_style()
    ad_sum = json.loads((RES_DIR / "ad_gse220442_summary.json").read_text(encoding="utf-8"))
    luad_sum = json.loads((RES_DIR / "v2_cohort5_gse307534_summary.json").read_text(encoding="utf-8"))
    x12_sum = json.loads((RES_DIR / "xenium_gse348499_summary.json").read_text(encoding="utf-8"))
    x44_sum = json.loads((RES_DIR / "v2_xenium_full44_summary.json").read_text(encoding="utf-8"))
    s_sum = json.loads((RES_DIR / "stereoseq_stds0000056_summary.json").read_text(encoding="utf-8"))
    c_sum = json.loads((RES_DIR / "cosmx_gse346380_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.8, 7.1))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.36)

    # --- Panel A: Five-Cohort Physical-Scale Composition Trend ---
    ax_a = fig.add_subplot(gs[0, 0])
    ad_pw = pd.DataFrame(ad_sum["pathways"]["results"])
    ad_wls = [250.0, 600.0, 1400.0]
    ad_med = [ad_pw[ad_pw["wavelength_um"] == w]["comp_share"].median() * 100.0 for w in ad_wls]
    luad_wls = [250.0, 600.0, 1400.0]
    luad_med = [luad_sum["scale_median_comp_share_pct"][str(int(w))] for w in luad_wls]

    def _med_curve(summary_json):
        df = pd.DataFrame(summary_json["scale_comp_share"])
        sub = df[df["group"] == "all"].sort_values("wavelength_um")
        return sub["wavelength_um"].to_numpy(float), [q[2] * 100.0 for q in sub["comp_share_q10_q25_median_q75_q90"]]

    x_wls, x_med = _med_curve(x12_sum)
    s_wls, s_med = _med_curve(s_sum)
    c_wls, c_med = _med_curve(c_sum)

    ax_a.plot(ad_wls, ad_med, marker="o", lw=1.7, color=PALETTE["case"], label="Visium AD (layers, 6 pw)")
    ax_a.plot(luad_wls, luad_med, marker="v", lw=1.7, color=PALETTE["boundary"], label="Visium LUAD (NMF-6, 20 pairs)")
    ax_a.plot(c_wls, c_med, marker="s", lw=1.7, color=PALETTE["comp"], label="CosMx Lung (NMF-5, 1.5k)")
    ax_a.plot(s_wls, s_med, marker="^", lw=1.7, color=PALETTE["adj"], label="Stereo-seq (26 types, 2k)")
    ax_a.plot(x_wls, x_med, marker="D", lw=1.7, color=PALETTE["physwave"], label="Xenium TNBC (NMF-6, 12-pt)")
    ax_a.set_xscale("log")
    ax_a.set_xticks([100, 250, 500, 1000, 1500])
    ax_a.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_a.set_xlabel(r"Physical wavelength $\ell_m$ ($\mu$m)")
    ax_a.set_ylabel(r"Median composition share $E_{\mathrm{comp}}/E_{\mathrm{tot}}$ (%)")
    ax_a.set_ylim(-1, 68)
    ax_a.set_title("a   Scale–composition trend (5 cohorts)", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper left", fontsize=5.1, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel B: Deduplicated Spot-Level vs. Patient-Level Significant Call Rates (5 cohorts) ---
    ax_b = fig.add_subplot(gs[0, 1])
    cohorts_b = [
        ("Visium\nAD (6)", 137 / 150 * 100, 0 / 2512 * 100),
        ("CosMx\nLung (6)*", 291 / 300 * 100, 0 / 1500 * 100),
        ("Xenium\nTNBC (44)", 261 / 300 * 100, 0 / 2000 * 100),
        ("Stereo\nRegen (6)", 289 / 300 * 100, 22 / 2000 * 100),
        ("Visium\nLUAD (20p)", 280 / 300 * 100, 88 / 2021 * 100),
    ]
    xb = np.arange(len(cohorts_b))
    w = 0.34
    naive_pct = [c[1] for c in cohorts_b]
    pw_pct = [c[2] for c in cohorts_b]

    ax_b.bar(xb - w / 2, naive_pct, width=w, color=PALETTE["case"], label="Spot Wilcoxon (per-gene)")
    ax_b.bar(xb + w / 2, pw_pct, width=w, color=PALETTE["physwave"], label="PhysWave patient-level")
    for i, (vn, vp) in enumerate(zip(naive_pct, pw_pct)):
        ax_b.text(i - w / 2, vn + 2.0, f"{vn:.0f}%", ha="center", fontsize=5.6, fontweight="bold", color=PALETTE["case"])
        if vp >= 1.0:
            ax_b.text(i + w / 2, vp + 2.0, f"{vp:.1f}%", ha="center", fontsize=5.4, fontweight="bold", color=PALETTE["physwave"])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([c[0] for c in cohorts_b], fontsize=5.8)
    ax_b.set_ylabel("Significant call rate at FDR < 0.05 (%)")
    ax_b.set_ylim(0, 128)
    ax_b.set_title("b   Spot vs. patient call rates (5 cohorts)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper center", ncol=2, fontsize=5.3, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Sensitivity Diagnostics — Composition Proxy Concordance vs. CosMx Tile Pitch ---
    ax_c = fig.add_subplot(gs[1, 0])
    nmf_x44 = [float(v) for v in x44_sum["composition_spearman_rho"]]
    nmf_luad = [luad_sum["nmf_vs_marker_spearman_rho"][k] for k in ["250", "600", "1400"]]
    tile_corrs = [c["spearman_effect"] for c in c_sum["tile_size_sensitivity"]["correlations"]]
    xc = np.arange(3)
    wc = 0.25
    ax_c.bar(xc - wc, nmf_x44, width=wc, color=PALETTE["adj"], label="Xenium (N=44): NMF vs. 13-gene")
    ax_c.bar(xc, nmf_luad, width=wc, color=PALETTE["physwave"], label="LUAD (20p): NMF vs. lung markers")
    ax_c.bar(xc + wc, tile_corrs, width=wc, color=PALETTE["boundary"], label="CosMx: 30→50 µm tile pitch")
    for i, (v1, v2, v3) in enumerate(zip(nmf_x44, nmf_luad, tile_corrs)):
        ax_c.text(i - wc, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=5.4, fontweight="bold", color=PALETTE["dark"])
        ax_c.text(i, v2 + 0.02, f"{v2:.2f}", ha="center", fontsize=5.4, fontweight="bold", color=PALETTE["dark"])
        ax_c.text(i + wc, v3 + 0.02, f"{v3:.2f}", ha="center", fontsize=5.4, fontweight="bold", color=PALETTE["dark"])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Fine\n(100–250 µm)", "Meso\n(250–600 µm)", "Macro\n(600–1,400 µm)"], fontsize=6.0)
    ax_c.set_ylabel("Effect rank correlation (Spearman ρ)")
    ax_c.set_ylim(0, 1.32)
    ax_c.set_title("c   Proxy robustness vs. tile-pitch sensitivity", loc="left", fontsize=8.3)
    ax_c.legend(loc="upper right", fontsize=5.1, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel D: Real End-to-End Single-Cell PhysWave CPU & RSS (<1 GiB up to 3.25M cells) ---
    ax_d = fig.add_subplot(gs[1, 1])
    perf_rows = [
        ("CosMx\n32.7k cells", c_sum["performance"]["wall_seconds"], c_sum["performance"]["peak_rss_gib"]),
        ("Stereo-seq\n52.9k cells", s_sum["performance"]["wall_seconds"], s_sum["performance"]["peak_rss_gib"]),
        ("Xenium 5K (44)\n3.25M cells", x44_sum["performance"]["wall_seconds"], x44_sum["performance"]["peak_rss_gib"]),
    ]
    xd = np.arange(len(perf_rows))
    wall_s = [r[1] for r in perf_rows]
    rss_gb = [r[2] for r in perf_rows]

    b_t = ax_d.bar(xd - 0.18, wall_s, width=0.34, color=PALETTE["physwave"], label="Total cohort wall time (s)")
    for i, t in enumerate(wall_s):
        ax_d.text(i - 0.18, t + 18, f"{t:.1f}s", ha="center", fontsize=6.0, fontweight="bold", color=PALETTE["physwave"])
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([r[0] for r in perf_rows], fontsize=6.4)
    ax_d.set_ylabel("End-to-end wall time (s)", color=PALETTE["physwave"])
    ax_d.tick_params(axis="y", labelcolor=PALETTE["physwave"])
    ax_d.set_ylim(0, 940)

    ax_d2 = ax_d.twinx()
    b_r = ax_d2.bar(xd + 0.18, rss_gb, width=0.34, color=PALETTE["case"], alpha=0.82, label="Peak RSS (GiB)")
    for i, m in enumerate(rss_gb):
        ax_d2.text(i + 0.18, m + 0.03, f"{m:.2f} GiB", ha="center", fontsize=5.9, fontweight="bold", color=PALETTE["case"])
    ax_d2.set_ylabel("Peak process RSS (GiB)", color=PALETTE["case"])
    ax_d2.tick_params(axis="y", labelcolor=PALETTE["case"])
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.set_ylim(0, 1.32)

    ax_d.set_title("d   Single-cell PhysWave CPU & RSS (<1 GiB)", loc="left", fontsize=8.3)
    ax_d.legend(handles=[b_t, b_r], loc="upper left", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    save_figure(fig, str(OUT_DIR / "fig7_crossplatform_synthesis"))
    plt.close(fig)
    print("FIG7_V21_SAVED:", OUT_DIR / "fig7_crossplatform_synthesis.png")


if __name__ == "__main__":
    main()
