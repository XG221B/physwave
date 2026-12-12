"""Generate v3 Figure 5: Cross-Platform Scale-Composition Law, Replication Control, Proxy Robustness, and 3.25M-Cell Scalability.
Synthesizes all 6 primary cohorts across 4 spatial technologies (Visium, Xenium 5K, Stereo-seq, CosMx SMI; ~3.97M cells/spots).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def _load(name: str) -> dict:
    return json.loads((RES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def main() -> None:
    apply_pub_style()
    ad = _load("ad_gse220442_summary")
    lu = _load("v2_cohort5_gse307534_summary")
    pr = _load("v3_cohort6_gse278936_summary")
    x12 = _load("xenium_gse348499_summary")
    x44 = _load("v2_xenium_full44_summary")
    stereo = _load("stereoseq_stds0000056_summary")
    cos = _load("cosmx_gse346380_summary")
    naive = {r["cohort"]: r for r in _load("phase3_baselines_summary")["platform_table"]}
    ad_omni = _load("ad_gse220442_physwave")["methods"]["nugget_p2"]["energy"]["omnibus"]

    fig, axes = plt.subplots(2, 2, figsize=(7.9, 6.6))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.11, wspace=0.38, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # --- Panel A: Universal Scale-Composition Share Law Across All 6 Cohorts / 4 Technologies ---
    ad_share = pd.DataFrame(ad["pathways"]["results"]).groupby("wavelength_um").comp_share.median() * 100.0
    curves = [
        (ad_share.index, ad_share.values, "Visium AD (6 donors, pathways)", PALETTE["case"], "o"),
        (lu["wavelengths_um"], [lu["scale_median_comp_share_pct"][str(w)] for w in lu["wavelengths_um"]],
         "Visium LUAD (20 pairs)", PALETTE["boundary"], "v"),
        (pr["wavelengths_um"], [pr["scale_median_comp_share_pct"]["nmf"][str(int(w))] for w in pr["wavelengths_um"]],
         "Visium Prostate (39 pts)", PALETTE["physwave"], "P"),
    ]
    for s, name, col, marker in [
        (stereo, "Stereo-seq Axolotl (26 cell types)", PALETTE["adj"], "^"),
        (cos, "CosMx Lung (6 FOV blocks)", PALETTE["comp"], "s"),
        (x12, "Xenium TNBC (50 µm tiles)", "#64748B", "D"),
    ]:
        rows = sorted((r for r in s["scale_comp_share"] if r["group"] == "all"), key=lambda r: r["wavelength_um"])
        curves.append((
            [r["wavelength_um"] for r in rows],
            [100.0 * r["comp_share_q10_q25_median_q75_q90"][2] for r in rows],
            name, col, marker,
        ))
    for waves, share, label, color, marker in curves:
        ax_a.plot(waves, share, lw=1.35, ms=4.0, marker=marker, color=color, label=label)
    ax_a.set_xscale("log")
    ax_a.set_xticks([100, 250, 600, 1400], ["100", "250", "600", "1,400"])
    ax_a.set_xlabel("Physical wavelength (µm)")
    ax_a.set_ylabel("Median composition share (%)")
    ax_a.set_ylim(-2, 62)
    ax_a.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92)
    ax_a.set_title("a   Composition share rises with physical scale", loc="left", fontsize=8.3)

    # --- Panel B: Spot/Cell Wilcoxon Inflation vs Patient-Replicated PhysWave Omnibus ---
    cohorts = [
        ("AD\n(3v3)", 100.0 * naive["GSE220442"]["naive_spot_fdr05"] / naive["GSE220442"]["naive_spot_n_genes"],
         100.0 * sum(r["bh"] < 0.05 for r in ad_omni) / len(ad_omni)),
        ("Stereo\n(3v3)", 100.0 * naive["STDS0000056"]["naive_spot_fdr05"] / naive["STDS0000056"]["naive_spot_n_genes"],
         100.0 * stereo["energy"]["exact_omnibus_bh05"] / stereo["n_genes"]),
        ("CosMx\n(6 blk)", 100.0 * naive["GSE346380"]["naive_spot_fdr05"] / naive["GSE346380"]["naive_spot_n_genes"],
         100.0 * cos["energy"]["exact_omnibus_bh05"] / cos["n_genes"]),
        ("Xenium\n(44 pts)", 100.0 * naive["GSE348499"]["naive_spot_fdr05"] / naive["GSE348499"]["naive_spot_n_genes"],
         0.0),
        ("LUAD\n(20 pr)", 100.0 * lu["discoveries"]["spot_wilcoxon_first300_tested"] / 300.0,
         100.0 * lu["discoveries"]["physwave_exact_rand_omnibus"] / lu["n_tested_genes"]),
        ("Prostate\n(39 pts)", 100.0 * pr["discoveries"]["spot_wilcoxon_first300_tested"] / 300.0,
         100.0 * pr["discoveries"]["physwave_rand_omnibus"] / pr["n_tested_genes"]),
    ]
    xb = np.arange(len(cohorts))
    spot_pct = [c[1] for c in cohorts]
    rep_pct = [c[2] for c in cohorts]
    ax_b.bar(xb - 0.19, spot_pct, width=0.36, color=PALETTE["case"], edgecolor="white", label="Spot/cell Wilcoxon")
    ax_b.bar(xb + 0.19, rep_pct, width=0.36, color=PALETTE["physwave"], edgecolor="white", label="PhysWave patient omnibus")
    for x, v in zip(xb + 0.19, rep_pct):
        lbl = f"{v:.1f}%" if v > 0 else "0%"
        ax_b.text(x, v + 2.2, lbl, ha="center", va="bottom", fontsize=5.8, color=PALETTE["physwave"], fontweight="bold")
    ax_b.set_xticks(xb, [c[0] for c in cohorts], fontsize=6.1)
    ax_b.set_ylabel("Genes called at BH q < 0.05 (%)")
    ax_b.set_ylim(0, 122)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.legend(loc="upper center", ncol=2, fontsize=5.9, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    ax_b.set_title("b   Pseudo-replication audit across 6 cohorts", loc="left", fontsize=8.3)

    # --- Panel C: Label-Free NMF-6 vs Canonical Marker Concordance Across 3 Clinical Cohorts ---
    x_bands = np.arange(3)
    ax_c.plot(x_bands, x44["composition_spearman_rho"], marker="s", lw=1.6, ms=5, color=PALETTE["adj"],
              label="Xenium TNBC (44 pts, 3.25M cells)")
    ax_c.plot(x_bands, [pr["nmf_vs_marker_spearman_rho"][str(int(w))] for w in pr["wavelengths_um"]],
              marker="P", lw=1.6, ms=5.5, color=PALETTE["physwave"], label="Visium Prostate (39 pts)")
    ax_c.plot(x_bands, [lu["nmf_vs_marker_spearman_rho"][str(w)] for w in lu["wavelengths_um"]],
              marker="o", lw=1.6, ms=5, color=PALETTE["boundary"], label="Visium LUAD (20 pairs)")
    ax_c.plot(x_bands, [r["spearman_effect"] for r in cos["tile_size_sensitivity"]["correlations"]],
              marker="^", lw=1.3, ms=4.5, ls="--", color=PALETTE["comp"], label="CosMx tiling pitch (30 vs 50 µm)")
    ax_c.set_xticks(x_bands, ["Fine\n(150–250 µm)", "Middle\n(400–600 µm)", "Coarse\n(1,000–1,400 µm)"], fontsize=6.5)
    ax_c.set_ylabel("Effect rank correlation (Spearman ρ)")
    ax_c.set_ylim(0.0, 1.08)
    ax_c.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.94)
    ax_c.set_title("c   Label-free NMF robustness & pitch sensitivity", loc="left", fontsize=8.3)

    # --- Panel D: End-to-End Single-Cell Scalability (Sub-GiB Peak RAM up to 3.25M Cells) ---
    runs = [
        (cos["performance"]["wall_seconds"], cos["performance"]["peak_rss_gib"], f"CosMx\n{cos['n_cells']:,}\ncells"),
        (stereo["performance"]["wall_seconds"], stereo["performance"]["peak_rss_gib"], f"Stereo-seq\n{stereo['n_cells']:,}\ncells"),
        (pr["performance"]["physwave_wall_seconds"], pr["performance"]["peak_rss_gib"], f"Prostate Visium\n{pr['total_spots']:,}\nspots (39 pts)"),
        (x44["performance"]["wall_seconds"], x44["performance"]["peak_rss_gib"], f"Xenium 5K\n{x44['totals']['input_cells']:,}\ncells (44 pts)"),
    ]
    xd = np.arange(len(runs))
    walls = [r[0] for r in runs]
    mems = [r[1] for r in runs]
    bars = ax_d.bar(xd, walls, width=0.52, color=PALETTE["physwave"], alpha=0.88, edgecolor="white")
    for bar, w_s, m_g in zip(bars, walls, mems):
        ax_d.annotate(f"{w_s:.0f} s\n{m_g:.2f} GiB", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#0F172A")
    ax_d.set_xticks(xd, [r[2] for r in runs], fontsize=6.0)
    ax_d.set_ylabel("End-to-end wall time (s)")
    ax_d.set_ylim(0, max(walls) * 1.32)
    ax_d.set_title("d   Sub-GiB scalability to 3.25M single cells", loc="left", fontsize=8.3)

    save_figure(fig, str(OUT_DIR / "fig5_v3_crossplatform"))
    plt.close(fig)
    print("FIG5_V3_SAVED:", OUT_DIR / "fig5_v3_crossplatform.png")


if __name__ == "__main__":
    main()
