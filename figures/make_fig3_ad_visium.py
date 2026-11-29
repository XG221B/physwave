"""Generate Figure 3: Real Human Alzheimer's Disease Visium Cohort (GSE220442) Discoveries.
Reads 100% real processed data & JSON outputs from the repository.
"""
from __future__ import annotations

import json
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from scipy import sparse

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
READY_DIR = ROOT / "data" / "derived" / "GSE220442_ready"
OUT_DIR = ROOT / "figures"


def _norm_cp10k_gene(adata: ad.AnnData, gene: str) -> np.ndarray:
    X = sparse.csr_matrix(adata.layers["counts"], dtype=float)
    lib = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
    idx = int(adata.var_names.get_loc(gene))
    vals = X[:, idx].toarray().ravel() * (10000.0 / lib)
    return np.log1p(vals)


def main() -> None:
    apply_pub_style()
    ad_sum = json.loads((RES_DIR / "ad_gse220442_summary.json").read_text(encoding="utf-8"))
    xchk = json.loads((RES_DIR / "ad_gse220442_crosscheck.json").read_text(encoding="utf-8"))
    full_pw = json.loads((RES_DIR / "ad_gse220442_physwave.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.8, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.40, wspace=0.34)

    # --- Panel A: Scale-Resolved Composition Share across AD Pathways ---
    ax_a = fig.add_subplot(gs[0, 0])
    pw_df = pd.DataFrame(ad_sum["pathways"]["results"])
    pw_order = [
        ("Synaptic_Excitatory", "Synaptic excit."),
        ("Oligodendrocyte_Myelin", "Myelin / oligo."),
        ("Axonal_Cytoskeleton", "Axonal cytosk."),
        ("Microglia_Neuroinflammation", "Microglia / infl."),
        ("Reactive_Astrogliosis", "Reactive astro."),
        ("Stress_HeatShock", "Proteostasis HSP"),
    ]
    wls = [250.0, 600.0, 1400.0]
    wl_colors = [PALETTE["case"], PALETTE["physwave"], PALETTE["adj"]]
    wl_labels = ["250 µm (micro)", "600 µm (meso)", "1,400 µm (macro)"]
    y_pos = np.arange(len(pw_order))
    bh = 0.24
    for wi, (wl, col, lbl) in enumerate(zip(wls, wl_colors, wl_labels)):
        vals = []
        for pkey, _ in pw_order:
            row = pw_df[(pw_df["pathway"] == pkey) & (pw_df["wavelength_um"] == wl)].iloc[0]
            vals.append(row["comp_share"] * 100.0)
        ax_a.barh(y_pos + (wi - 1) * bh, vals, height=bh, color=col, label=lbl, edgecolor="white", lw=0.4)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in pw_order], fontsize=6.8)
    ax_a.invert_yaxis()
    ax_a.set_xlabel(r"Cortical layer composition share $E_{\mathrm{comp}}/E_{\mathrm{tot}}$ (%)")
    ax_a.set_xlim(0, 86)
    ax_a.set_title("a   Composition share across physical scales", loc="left", fontsize=8.3)
    ax_a.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel B: Orthogonality — Mean DE (Pseudobulk) vs. Spatial Remodeling (PhysWave) ---
    ax_b = fig.add_subplot(gs[0, 1])
    sc_df = pd.DataFrame(xchk["merged_scatter"])
    x_pb = -np.log10(np.clip(sc_df["pb_p"].to_numpy(float), 1e-28, 1.0))
    y_pw = -np.log10(np.clip(sc_df["pw_eb_p"].to_numpy(float), 1e-6, 1.0))
    # Cap x for clean display while annotating extreme pseudobulk genes
    x_disp = np.minimum(x_pb, 14.0)

    is_pw_only = (sc_df["pw_eb_p"] < 0.05) & (sc_df["pb_p"] >= 0.05)
    is_pb_only = (sc_df["pw_eb_p"] >= 0.05) & (sc_df["pb_p"] < 0.05)
    is_both = (sc_df["pw_eb_p"] < 0.05) & (sc_df["pb_p"] < 0.05)
    is_bg = ~(is_pw_only | is_pb_only | is_both)

    ax_b.scatter(x_disp[is_bg], y_pw[is_bg], s=6, color="#CBD5E1", alpha=0.55, rasterized=True)
    ax_b.scatter(x_disp[is_pb_only], y_pw[is_pb_only], s=10, color=PALETTE["comp"], alpha=0.7, label=f"Mean DE only (n={int(is_pb_only.sum())})")
    ax_b.scatter(x_disp[is_pw_only], y_pw[is_pw_only], s=14, color=PALETTE["physwave"], alpha=0.85, label=f"Exploratory spatial (n={int(is_pw_only.sum())})")
    ax_b.scatter(x_disp[is_both], y_pw[is_both], s=18, color=PALETTE["boundary"], alpha=0.95, label=f"Both (n={int(is_both.sum())})")

    ax_b.axhline(-np.log10(0.05), color="#64748B", ls="--", lw=0.8)
    ax_b.axvline(-np.log10(0.05), color="#64748B", ls="--", lw=0.8)

    label_genes = {
        "APOE": (1.60, 0.13),
        "APP": (1.60, -0.12),
        "HSP90AA1": (2.00, 0.14),
        "CHI3L1": (-2.15, 0.12),
        "TREM2": (-1.10, 0.16),
    }
    sc_idx = sc_df.set_index("gene")
    for g, (dx, dy) in label_genes.items():
        if g not in sc_idx.index:
            continue
        r = sc_idx.loc[g]
        gx = min(-np.log10(max(float(r["pb_p"]), 1e-28)), 14.0)
        gy = -np.log10(max(float(r["pw_eb_p"]), 1e-6))
        ax_b.annotate(
            g,
            xy=(gx, gy),
            xytext=(gx + dx, gy + dy),
            fontsize=5.6,
            fontweight="bold",
            color=PALETTE["dark"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5),
        )

    rho = xchk["spearman_pw_vs_pb_rho"]
    rho_p = xchk["spearman_pw_vs_pb_p"]
    ax_b.text(0.97, 0.72, f"Spearman ρ = {rho:.3f}\n(p = {rho_p:.2f})", transform=ax_b.transAxes,
              ha="right", va="top", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.92))
    ax_b.set_xlim(-0.3, 14.8)
    ax_b.set_ylim(0, max(3.35, 1.08*y_pw.max()))
    ax_b.set_xlabel(r"Pseudobulk mean DE $-\log_{10}(p)$ (capped at 14)")
    ax_b.set_ylabel(r"PhysWave HF-nugget $-\log_{10}(p_{\mathrm{EB}})$")
    ax_b.set_title("b   Spatial vs. mean DE (2,512 AD genes)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Fine-vs-Coarse Scale Shift (250 vs 1,400 um) Volcano ---
    ax_c = fig.add_subplot(gs[1, 0])
    fvc_df = pd.DataFrame(full_pw["methods"]["nugget_p2"]["energy"]["fine_vs_coarse"])
    fx = fvc_df["eb_t"].to_numpy(float)
    fy = -np.log10(np.clip(fvc_df["eb_p"].to_numpy(float), 1e-6, 1.0))
    sig_pos = (fvc_df["eb_p"] < 0.05) & (fvc_df["eb_t"] > 0)
    sig_neg = (fvc_df["eb_p"] < 0.05) & (fvc_df["eb_t"] < 0)
    bg_f = ~(sig_pos | sig_neg)

    ax_c.scatter(fx[bg_f], fy[bg_f], s=6, color="#CBD5E1", alpha=0.55, rasterized=True)
    ax_c.scatter(fx[sig_pos], fy[sig_pos], s=15, color=PALETTE["case"], alpha=0.9, label=f"Positive, nominal p < 0.05 (n={int(sig_pos.sum())})")
    ax_c.scatter(fx[sig_neg], fy[sig_neg], s=15, color=PALETTE["physwave"], alpha=0.9, label=f"Negative, nominal p < 0.05 (n={int(sig_neg.sum())})")
    ax_c.axhline(-np.log10(0.05), color="#64748B", ls="--", lw=0.8)
    ax_c.axvline(0.0, color="#94A3B8", ls=":", lw=0.8)

    fvc_idx = fvc_df.set_index("gene")
    fvc_labels = {
        "HSP90AA1": (-1.40, 0.08),
        "NEFL": (-1.20, 0.14),
        "OLIG1": (0.32, -0.14),
    }
    for g, (dx, dy) in fvc_labels.items():
        if g not in fvc_idx.index:
            continue
        r = fvc_idx.loc[g]
        gx, gy = float(r["eb_t"]), -np.log10(max(float(r["eb_p"]), 1e-6))
        ax_c.annotate(
            g,
            xy=(gx, gy),
            xytext=(gx + dx, gy + dy),
            fontsize=5.8,
            fontweight="bold",
            color=PALETTE["dark"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5),
        )
    ax_c.set_xlabel(r"Fine-vs-coarse scale shift $t_{\mathrm{EB}}$ (250 vs. 1,400 $\mu$m)")
    ax_c.set_ylabel(r"$-\log_{10}(p_{\mathrm{EB}})$")
    ax_c.set_ylim(0, max(2.75, 1.12*fy.max()))
    ax_c.set_title("c   Fine-vs-coarse scale shift (GSE220442)", loc="left", fontsize=8.3)
    ax_c.legend(loc="upper left", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel D: Real Tissue Spatial Maps — HSP90AA1 (Control 1_1 vs AD T4857) + GM/WM Collar ---
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.08)
    ad_ctrl = ad.read_h5ad(READY_DIR / "GSE220442_1_1.h5ad")
    ad_case = ad.read_h5ad(READY_DIR / "GSE220442_T4857.h5ad")
    v_ctrl = _norm_cp10k_gene(ad_ctrl, "HSP90AA1")
    v_case = _norm_cp10k_gene(ad_case, "HSP90AA1")
    vmin = float(np.percentile(np.concatenate([v_ctrl, v_case]), 5))
    vmax = float(np.percentile(np.concatenate([v_ctrl, v_case]), 98))

    for sub_i, (adata_s, vals_s, title_s) in enumerate([
        (ad_ctrl, v_ctrl, "Control (1_1)"),
        (ad_case, v_case, "AD (T4857)"),
    ]):
        ax_s = fig.add_subplot(gs_d[0, sub_i])
        xy = np.asarray(adata_s.obsm["spatial"], dtype=float) / 1000.0  # mm
        collar = adata_s.obs["gm_wm_collar"].to_numpy(bool)
        sc = ax_s.scatter(xy[:, 0], xy[:, 1], c=vals_s, cmap="viridis", vmin=vmin, vmax=vmax, s=2.2, linewidths=0, rasterized=True)
        ax_s.scatter(xy[collar, 0], xy[collar, 1], facecolors="none", edgecolors="#F43F5E", s=4.5, linewidths=0.35, alpha=0.75, label="GM/WM collar")
        ax_s.set_aspect("equal")
        ax_s.invert_yaxis()
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        bar = AnchoredSizeBar(ax_s.transData, 1., "1 mm", "lower left", pad=.2, sep=1,
                              size_vertical=.06, frameon=True, fontproperties={"size": 5.5})
        bar.patch.set(facecolor="white", edgecolor="none", alpha=.88)
        ax_s.add_artist(bar)
        for sp in ax_s.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.6)
        ax_s.set_xlabel(title_s, fontsize=7.0, fontweight="bold")
        if sub_i == 0:
            ax_s.set_title("d   HSP90AA1 map & GM/WM collar", loc="left", fontsize=8.3, pad=10)
        else:
            cbar = fig.colorbar(sc, ax=ax_s, fraction=0.052, pad=0.05, shrink=0.82)
            cbar.set_label("log1p(CP10K)", fontsize=5.8)
            cbar.ax.tick_params(labelsize=5.4)

    save_figure(fig, str(OUT_DIR / "fig3_ad_visium"))
    plt.close(fig)
    print("FIG3_SAVED:", OUT_DIR / "fig3_ad_visium.png")


if __name__ == "__main__":
    main()
