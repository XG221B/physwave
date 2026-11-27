"""Generate Figure 2: Simulation Calibration, Power, Deconfounding, Boundary Localization & CPU Scaling.
Reads 100% real measured JSON outputs from D:/physwave_paper/results/.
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
    records = scen_data["results"]

    fig = plt.figure(figsize=(7.8, 7.9))
    gs = fig.add_gridspec(3, 2, hspace=0.46, wspace=0.40)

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
    max_x = 0.0
    max_y = 0.0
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
    ax_a.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.9)

    # --- Panel B: Empirical FPR @ alpha=0.05 across cohort sizes ---
    ax_b = fig.add_subplot(gs[0, 1])
    sizes = ["5v5", "10v10", "20v20"]
    x = np.arange(len(sizes))
    bar_specs = [
        ("PhysWave", "PhysWave rand.", PALETTE["physwave"]),
        ("PhysWave_EB", "PhysWave EB", PALETTE["adj"]),
        ("Patient_MultiRadius_Moran", "Multi-radius Moran", PALETTE["comp"]),
        ("Naive_PseudoReplicated", "Naive pseudo-rep.", PALETTE["case"]),
    ]
    w = 0.19
    for idx, (key, lbl, col) in enumerate(bar_specs):
        vals, lo_err, hi_err = [], [], []
        for sz in sizes:
            entry = null_data["results"][sz][key]["fpr"]["0.05"]
            v = entry["fpr"] * 100.0
            lo, hi = entry["wilson95"]
            vals.append(v)
            lo_err.append(max(0.0, v - lo * 100.0))
            hi_err.append(max(0.0, hi * 100.0 - v))
        offset = (idx - 1.5) * w
        ax_b.bar(x + offset, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        ax_b.errorbar(x + offset, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="#111827", elinewidth=0.8, capsize=2)
    ax_b.axhline(5.0, color="#111827", ls="--", lw=0.9, label="Nominal 5%")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(sizes)
    ax_b.set_ylabel("Empirical FPR at α = 0.05 (%)")
    ax_b.set_ylim(0, 39)
    ax_b.set_title("b   Type-I error control (95% Wilson CI)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper center", fontsize=5.7, ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Micro-Scale Aggregation Power (NB counts, effect=0.5, raw E_adj) ---
    ax_c = fig.add_subplot(gs[1, 0])
    micro_methods = [
        ("PhysWave", r"PhysWave (raw $E_{\mathrm{adj}}$)", PALETTE["physwave"]),
        ("Patient_MultiRadius_Moran", "Multi-radius Moran", PALETTE["comp"]),
        ("Pseudobulk_MeanDE", "Pseudobulk MeanDE", PALETTE["neutral"]),
    ]
    w_c = 0.24
    for idx, (mkey, lbl, col) in enumerate(micro_methods):
        tprs, ses = [], []
        for sz in sizes:
            rec = _find_rec(records, size=sz, scenario="micro_scale_aggregation", effect=0.5, assay="nb_count", method=mkey)
            tprs.append(rec["metrics"]["tpr_at_bh_005"] * 100.0)
            ses.append(rec["monte_carlo_se"]["tpr_at_bh_005"] * 100.0 * 1.96)
        offset = (idx - 1.0) * w_c
        ax_c.bar(x + offset, tprs, width=w_c, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        ax_c.errorbar(x + offset, tprs, yerr=ses, fmt="none", ecolor="#111827", elinewidth=0.8, capsize=2)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(sizes)
    ax_c.set_ylabel("Power / TPR at BH-FDR ≤ 0.05 (%)")
    ax_c.set_ylim(0, 112)
    ax_c.set_title(r"c   Micro-scale (NB, raw $E_{\mathrm{adj}}$, eff=0.5)", loc="left", fontsize=8.3)
    ax_c.legend(loc="upper left", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel D: Macro-to-Boundary Redistribution (10v10, NB counts, eff=0.5, raw) ---
    ax_d = fig.add_subplot(gs[1, 1])
    b_items = [
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="PhysWave_D_partial"),
         "Raw\n" + r"$D_\partial$ collar", PALETTE["boundary"]),
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="PhysWave"),
         "Raw\nglobal", PALETTE["physwave"]),
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="Patient_MultiRadius_Moran"),
         "Multi-rad.\nMoran", PALETTE["comp"]),
        (_find_rec(records, size="10v10", scenario="macro_to_boundary_redistribution", effect=0.5, assay="nb_count", method="Acquisition_edge_D"),
         "Acq. edge\n(neg. ctrl)", PALETTE["neutral"]),
    ]
    xb = np.arange(len(b_items))
    tprs_b = [r["metrics"]["tpr_at_bh_005"] * 100.0 for r, _, _ in b_items]
    aurocs_b = [r["metrics"]["auroc"] * 100.0 for r, _, _ in b_items]
    ax_d.bar(xb - 0.18, tprs_b, width=0.34, color=[c for _, _, c in b_items], edgecolor="white", label="TPR @ FDR≤0.05 (%)")
    ax_d.bar(xb + 0.18, aurocs_b, width=0.34, color=[c for _, _, c in b_items], alpha=0.38, edgecolor="#111827", linewidth=0.6, hatch="//", label="AUROC (×100)")
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels([lbl for _, lbl, _ in b_items], fontsize=6.4)
    ax_d.set_ylabel("Score (%)")
    ax_d.set_ylim(0, 118)
    ax_d.set_title("d   Boundary localization (10v10, raw, NB)", loc="left", fontsize=8.3)
    ax_d.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel E: Pure Composition Shift Leakage (10v10, NB counts, eff=1.25, raw E_adj) ---
    ax_e = fig.add_subplot(gs[2, 0])
    noises = [0.0, 0.05, 0.15]
    xe = np.arange(len(noises))
    adj_rates, tot_rates, moran_rates = [], [], []
    for ns in noises:
        r_adj = _find_rec(records, size="10v10", scenario="pure_composition_shift", effect=1.25, assay="nb_count", proportion_noise_sd=ns, method="PhysWave")
        r_tot = _find_rec(records, size="10v10", scenario="pure_composition_shift", effect=1.25, assay="nb_count", proportion_noise_sd=ns, method="PhysWave_E_tot")
        r_mor = _find_rec(records, size="10v10", scenario="pure_composition_shift", effect=1.25, assay="nb_count", proportion_noise_sd=ns, method="Unadjusted_Moran")
        adj_rates.append(r_adj["metrics"]["composition_leakage_call_rate"] * 100.0)
        tot_rates.append(r_tot["metrics"]["composition_leakage_call_rate"] * 100.0)
        moran_rates.append(r_mor["metrics"]["composition_leakage_call_rate"] * 100.0)

    w_e = 0.24
    ax_e.bar(xe - w_e, adj_rates, width=w_e, color=PALETTE["adj"], label=r"Raw $E_{\mathrm{adj}}$")
    ax_e.bar(xe, tot_rates, width=w_e, color=PALETTE["comp"], label=r"Unadjusted $E_{\mathrm{tot}}$")
    ax_e.bar(xe + w_e, moran_rates, width=w_e, color=PALETTE["case"], label="Unadjusted Moran")
    ax_e.axhline(5.0, color="#111827", ls="--", lw=0.9, label="Nominal 5%")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(["0% (exact)", "5% noise", "15% noise"])
    ax_e.set_xlabel("Proportion estimation error SD")
    ax_e.set_ylabel("False architecture call rate (%)")
    ax_e.set_ylim(0, 128)
    ax_e.set_title(r"e   Composition shift (10v10, raw $E_{\mathrm{adj}}$, NB)", loc="left", fontsize=8.3)
    ax_e.legend(loc="upper center", fontsize=5.6, ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB")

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
    ax_f.set_ylim(0, max(t_flt) * 1.32)

    ax_f2 = ax_f.twinx()
    l3, = ax_f2.plot(nodes / 1000.0, rss_mb, marker="^", color=PALETTE["case"], lw=1.5, ls=":", label="Peak RSS (MB)")
    ax_f2.set_ylabel("Single-process peak RSS (MB)", color=PALETTE["case"])
    ax_f2.tick_params(axis="y", labelcolor=PALETTE["case"])
    ax_f2.spines["right"].set_visible(True)
    ax_f2.spines["top"].set_visible(False)
    ax_f2.set_ylim(0, max(rss_mb) * 1.38)

    ax_f.set_title("f   CPU scaling (i5-13500HX, 1k–50k nodes)", loc="left", fontsize=8.3)
    ax_f.legend(handles=[l1, l2, l3], loc="upper left", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    save_figure(fig, str(OUT_DIR / "fig2_simulation_benchmarks"))
    plt.close(fig)
    print("FIG2_SAVED:", OUT_DIR / "fig2_simulation_benchmarks.png")


if __name__ == "__main__":
    main()
