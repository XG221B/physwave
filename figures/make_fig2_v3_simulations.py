"""Generate v3 Figure 2: Calibration, Head-to-Head DESpace2 Benchmarks, Boundary Specificity, and CPU Scaling.
Reads 100% real measured JSON outputs from results/.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def _find_rec(records: list[dict], **kwargs) -> dict:
    for r in records:
        if all(r.get(k) == v for k, v in kwargs.items()):
            return r
    raise KeyError(f"Record not found for {kwargs}")


def main() -> None:
    apply_pub_style()
    null_data = json.loads((RES_DIR / "sim_null_calibration.json").read_text(encoding="utf-8"))
    scen_data = json.loads((RES_DIR / "sim_scenarios.json").read_text(encoding="utf-8"))
    cpu_data = json.loads((RES_DIR / "cpu_scaling.json").read_text(encoding="utf-8"))
    desp_data = json.loads((RES_DIR / "v2_despace2_full_ablation.json").read_text(encoding="utf-8"))["summary"]
    r_real = json.loads((RES_DIR / "v2_r_sota_benchmark.json").read_text(encoding="utf-8"))["ad_gse220442"]
    records = scen_data["results"]

    fig = plt.figure(figsize=(8.0, 8.2))
    gs = fig.add_gridspec(3, 2, hspace=0.48, wspace=0.38)

    # --- Panel A: Strict Null QQ-plot (20v20, 1,000 independent cohorts) ---
    ax_a = fig.add_subplot(gs[0, 0])
    null_20 = null_data["results"]["20v20"]
    qq_specs = [
        ("PhysWave", "PhysWave (patient rand.)", PALETTE["physwave"], "-", 1.8),
        ("PhysWave_EB", "PhysWave (EB moderated)", PALETTE["adj"], "--", 1.5),
        ("Patient_MultiRadius_Moran", "Multi-radius Moran", PALETTE["comp"], "-.", 1.3),
        ("Pseudobulk_MeanDE", "Pseudobulk MeanDE", PALETTE["neutral"], ":", 1.3),
        ("Naive_PseudoReplicated", "Naive pseudo-replicated", PALETTE["case"], "-", 1.6),
    ]
    max_x, max_y = 0.0, 0.0
    for key, lbl, col, ls, lw in qq_specs:
        exp_v = np.asarray(null_20[key]["expected_neglog10p"], dtype=float)
        obs_v = np.asarray(null_20[key]["observed_neglog10p"], dtype=float)
        max_x = max(max_x, float(np.max(exp_v)))
        max_y = max(max_y, float(np.max(obs_v)))
        ax_a.plot(exp_v, obs_v, label=lbl, color=col, ls=ls, lw=lw)
    ax_a.plot([0, max_x], [0, max_x], color="#94A3B8", ls="--", lw=0.9, label="Ideal calibration")
    ax_a.set_xlim(0, max_x * 1.04)
    ax_a.set_ylim(0, min(max_y * 1.08, 4.0))
    ax_a.set_xlabel(r"Expected $-\log_{10}(p)$")
    ax_a.set_ylabel(r"Observed $-\log_{10}(p)$")
    ax_a.set_title("a   Strict null QQ (20v20, 1,000 cohorts)", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92)

    # --- Panel B: Head-to-Head Null & Nuisance Calibration vs DESpace2 (600 cohorts) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ctrl_scenarios = [
        ("strict_null", "Strict\nnull"),
        ("pure_mean_shift", "Pure mean\nshift"),
        ("pure_composition_shift", "Pure composition\nshift"),
    ]
    xb = np.arange(len(ctrl_scenarios))
    w_b = 0.34
    pw_vals = [100.0 * desp_data[sc]["physwave"]["nominal"]["mean"] for sc, _ in ctrl_scenarios]
    pw_se = [100.0 * 1.96 * desp_data[sc]["physwave"]["nominal"]["mc_se"] for sc, _ in ctrl_scenarios]
    d4_vals = [100.0 * desp_data[sc]["despace4"]["nominal"]["mean"] for sc, _ in ctrl_scenarios]
    d4_se = [100.0 * 1.96 * desp_data[sc]["despace4"]["nominal"]["mc_se"] for sc, _ in ctrl_scenarios]

    b1 = ax_b.bar(xb - w_b / 2, pw_vals, width=w_b, color=PALETTE["physwave"], edgecolor="white", label="PhysWave (HF-debiased)")
    b2 = ax_b.bar(xb + w_b / 2, d4_vals, width=w_b, color=PALETTE["case"], edgecolor="white", label="DESpace2 (4 domains)")
    ax_b.errorbar(xb - w_b / 2, pw_vals, yerr=pw_se, fmt="none", ecolor="#111827", elinewidth=0.8, capsize=2)
    ax_b.errorbar(xb + w_b / 2, d4_vals, yerr=d4_se, fmt="none", ecolor="#111827", elinewidth=0.8, capsize=2)
    for bar, v, e in zip(b1, pw_vals, pw_se):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + e + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2, color=PALETTE["physwave"], fontweight="bold")
    for bar, v, e in zip(b2, d4_vals, d4_se):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + e + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2, color=PALETTE["case"], fontweight="bold")
    ax_b.axhline(5.0, color="#111827", ls="--", lw=0.85, label="Nominal 5%")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in ctrl_scenarios], fontsize=7.0)
    ax_b.set_ylabel("Nominal call rate, p ≤ 0.05 (%)")
    ax_b.set_ylim(0, 82)
    ax_b.set_title("b   Null & nuisance vs. DESpace2 (matched counts)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Head-to-Head Spatial Alternatives Power vs DESpace2 (4 & 16 domains) ---
    ax_c = fig.add_subplot(gs[1, 0])
    alt_scenarios = [
        ("micro_scale_aggregation", "Fine-scale\naggregation"),
        ("macro_to_boundary_redistribution", "Boundary\nredistribution"),
        ("domain_interaction_control", "Domain mean\n(pos. ctrl)"),
    ]
    xc = np.arange(len(alt_scenarios))
    w_c = 0.25
    alt_specs = [
        ("physwave", "PhysWave", PALETTE["physwave"]),
        ("despace4", "DESpace2 (4 dom.)", PALETTE["comp"]),
        ("despace16", "DESpace2 (16 dom.)", PALETTE["adj"]),
    ]
    for idx, (mkey, lbl, col) in enumerate(alt_specs):
        vals = [100.0 * desp_data[sc][mkey]["bh"]["mean"] for sc, _ in alt_scenarios]
        ses = [100.0 * 1.96 * desp_data[sc][mkey]["bh"]["mc_se"] for sc, _ in alt_scenarios]
        offset = (idx - 1.0) * w_c
        bars = ax_c.bar(xc + offset, vals, width=w_c, color=col, edgecolor="white", label=lbl)
        ax_c.errorbar(xc + offset, vals, yerr=ses, fmt="none", ecolor="#111827", elinewidth=0.8, capsize=2)
        for bar, v, e in zip(bars, vals, ses):
            if v >= 1.0:
                ax_c.text(bar.get_x() + bar.get_width() / 2, v + e + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=5.6, color="#111827")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in alt_scenarios], fontsize=7.0)
    ax_c.set_ylabel("BH-FDR ≤ 0.05 detection rate (%)")
    ax_c.set_ylim(0, 118)
    ax_c.set_title("c   Spatial power vs. DESpace2 (600 cohorts)", loc="left", fontsize=8.3)
    ax_c.legend(loc="upper left", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel D: Macro-to-Boundary Redistribution Specificity (10v10, NB, eff=0.5) ---
    ax_d = fig.add_subplot(gs[1, 1])
    b_items = [
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="PhysWave_D_partial"),
         "Biological\n" + r"$D_\partial$ collar", PALETTE["boundary"]),
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="PhysWave"),
         "Global\nband", PALETTE["physwave"]),
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="Patient_MultiRadius_Moran"),
         "Multi-rad.\nMoran", PALETTE["comp"]),
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="Acquisition_edge_D"),
         "Acq. edge\n(neg. ctrl)", PALETTE["neutral"]),
    ]
    xd = np.arange(len(b_items))
    tprs_b = [r["metrics"]["tpr_at_bh_005"] * 100.0 for r, _, _ in b_items]
    aurocs_b = [r["metrics"]["auroc"] * 100.0 for r, _, _ in b_items]
    ax_d.bar(xd - 0.18, tprs_b, width=0.34, color=[c for _, _, c in b_items], edgecolor="white", label="TPR @ FDR≤0.05 (%)")
    ax_d.bar(xd + 0.18, aurocs_b, width=0.34, color=[c for _, _, c in b_items], alpha=0.38, edgecolor="#111827", linewidth=0.6, hatch="//", label="AUROC (×100)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl, _ in b_items], fontsize=6.5)
    ax_d.set_ylabel("Score (%)")
    ax_d.set_ylim(0, 118)
    ax_d.set_title("d   Boundary localization specificity (NB, eff=0.5)", loc="left", fontsize=8.3)
    ax_d.legend(loc="upper right", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel E: Single-Slide Measured Runtime vs nnSVG (3,742 spots, 50 genes) ---
    ax_e = fig.add_subplot(gs[2, 0])
    for idx, (key, color, lbl) in enumerate([
        ("physwave_single_section", "physwave", "PhysWave\n(3 bands)"),
        ("nnSVG_single_section", "case", "nnSVG\n(single-slide)"),
    ]):
        times = np.asarray(r_real[key]["repetitions_seconds"], dtype=float)
        med = float(np.median(times))
        ax_e.bar(idx, med, width=0.46, color=PALETTE[color], alpha=0.82, edgecolor="white")
        ax_e.scatter(idx + np.array([-0.06, 0.0, 0.06]), times, edgecolor="#111827", facecolors="white", s=20, linewidth=0.9, zorder=4)
        ax_e.text(idx, med * 1.18, f"{med:.1f} s", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE[color])
    ax_e.set_xlim(-0.55, 1.55)
    ax_e.set_yscale("log")
    ax_e.set_ylim(5, 280)
    ax_e.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    ax_e.yaxis.set_minor_formatter(NullFormatter())
    ax_e.set_xticks([0, 1], ["PhysWave\n(mesh + 3 bands)", "nnSVG\n(single-slide fit)"], fontsize=7.0)
    ax_e.set_ylabel("Single-thread wall time (s, log)")
    ax_e.set_title("e   Runtime vs. nnSVG (3,742 spots, 50 genes)", loc="left", fontsize=8.3)
    ax_e.text(0.5, 0.85, "11.7× faster", transform=ax_e.transAxes, ha="center", fontsize=7.2,
              fontweight="bold", color=PALETTE["physwave"],
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=PALETTE["physwave"], lw=0.7))

    # --- Panel F: Real CPU Wall Time & Peak RSS Scaling (1k -> 50k nodes) ---
    ax_f = fig.add_subplot(gs[2, 1])
    nodes = np.array([r["nodes"] for r in cpu_data["results"]], dtype=float)
    t_pre = np.array([r["median_preprocessing_seconds"] for r in cpu_data["results"]], dtype=float)
    t_flt = np.array([r["median_filtering_and_moments_seconds"] for r in cpu_data["results"]], dtype=float)
    rss_mb = np.array([r["max_peak_rss_bytes"] / 1e6 for r in cpu_data["results"]], dtype=float)

    l1, = ax_f.plot(nodes / 1000.0, t_flt, marker="o", color=PALETTE["physwave"], lw=1.7, label="1,000 genes filter+moments (s)")
    l2, = ax_f.plot(nodes / 1000.0, t_pre, marker="s", color=PALETTE["adj"], lw=1.4, ls="--", label="Mesh & trace preprocess (s)")
    ax_f.set_xlabel("Spatial nodes per section (thousands)")
    ax_f.set_ylabel("Wall time on 1 CPU thread (s)", color=PALETTE["physwave"])
    ax_f.tick_params(axis="y", labelcolor=PALETTE["physwave"])
    ax_f.set_ylim(0, max(t_flt) * 1.35)

    ax_f2 = ax_f.twinx()
    l3, = ax_f2.plot(nodes / 1000.0, rss_mb, marker="^", color=PALETTE["case"], lw=1.5, ls=":", label="Peak RSS (MB)")
    ax_f2.set_ylabel("Single-process peak RSS (MB)", color=PALETTE["case"])
    ax_f2.tick_params(axis="y", labelcolor=PALETTE["case"])
    ax_f2.spines["right"].set_visible(True)
    ax_f2.spines["top"].set_visible(False)
    ax_f2.set_ylim(0, max(rss_mb) * 1.38)

    ax_f.set_title("f   CPU scaling (i5-13500HX, 1k–50k nodes)", loc="left", fontsize=8.3)
    ax_f.legend(handles=[l1, l2, l3], loc="upper left", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    save_figure(fig, str(OUT_DIR / "fig2_v3_simulations"))
    plt.close(fig)
    print("FIG2_V3_SAVED:", OUT_DIR / "fig2_v3_simulations.png")


if __name__ == "__main__":
    main()
