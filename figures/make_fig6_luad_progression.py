"""Generate Figure 6 (Cohort 5): Paired 20-Patient Human Lung Adenocarcinoma Progression (GSE307534, 503,991 Visium CytAssist spots).
Reads 100% real measured outputs from results/v2_cohort5_gse307534_summary.json and paired P1 AAH/LUAD Visium sections.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import io as sio

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
PROC_DIR = ROOT / "data" / "processed" / "GSE307534"
OUT_DIR = ROOT / "figures"


def _load_gene_map(gsm: str, gene: str) -> tuple[np.ndarray, np.ndarray]:
    sdir = PROC_DIR / gsm
    with gzip.open(sdir / "barcodes.tsv.gz", "rt", encoding="utf-8") as f:
        barcodes = np.array([l.strip() for l in f if l.strip()])
    with gzip.open(sdir / "features.tsv.gz", "rt", encoding="utf-8") as f:
        rows = [l.strip().split("\t") for l in f if l.strip()]
    names = np.array([r[1] if len(r) > 1 else r[0] for r in rows])
    ftypes = np.array([r[2] if len(r) > 2 else "Gene Expression" for r in rows])
    with gzip.open(sdir / "matrix.mtx.gz", "rb") as f:
        mat = sio.mmread(f).tocsc()
    keep = ftypes == "Gene Expression"
    mat = mat[keep, :]
    names = names[keep]
    _, uniq_idx = np.unique(names, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    mat = mat[uniq_idx, :].T.tocsr()
    names = names[uniq_idx]

    sf = json.loads((sdir / "scalefactors_json.json").read_text(encoding="utf-8"))
    um_per_px = 55.0 / float(sf["spot_diameter_fullres"])
    pos_file = sdir / "tissue_positions.csv"
    if not pos_file.exists():
        pos_file = sdir / "tissue_positions_list.csv"
    first = pos_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    if "in_tissue" in first:
        df_pos = pd.read_csv(pos_file)
        df_pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    else:
        df_pos = pd.read_csv(pos_file, header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
    df_pos["in_tissue"] = pd.to_numeric(df_pos["in_tissue"], errors="coerce").fillna(0).astype(int)
    df_pos = df_pos[df_pos["in_tissue"] == 1].set_index("barcode")

    common_bc = [b for b in barcodes if b in df_pos.index]
    bc_idx = {b: i for i, b in enumerate(barcodes)}
    row_sel = np.array([bc_idx[b] for b in common_bc], dtype=int)
    X = mat[row_sel, :].tocsr()
    lib = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
    g_idx = int(np.where(names == gene)[0][0])
    vals = np.log1p(X[:, g_idx].toarray().ravel() * (10000.0 / lib))
    pos_sub = df_pos.loc[common_bc]
    xy_mm = np.column_stack([
        pos_sub["pxl_col"].to_numpy(float) * um_per_px / 1000.0,
        pos_sub["pxl_row"].to_numpy(float) * um_per_px / 1000.0,
    ])
    return xy_mm, vals


def main() -> None:
    apply_pub_style()
    s = json.loads((RES_DIR / "v2_cohort5_gse307534_summary.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(s["per_gene_table"])

    fig = plt.figure(figsize=(7.8, 7.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.08], hspace=0.44, wspace=0.36)

    # --- Panel A: PhysWave Spatial Remodeling vs Paired edgeR Mean DE (2,021 genes) ---
    ax_a = fig.add_subplot(gs[0, 0])
    x_de = -np.log10(np.clip(df["edger_p"].to_numpy(float), 1e-12, 1.0))
    y_pw = -np.log10(np.clip(df["min_eb_p"].to_numpy(float), 1e-12, 1.0))
    is_omni = df["q_rand"].to_numpy(float) < 0.05
    is_de = (df["edger_fdr"].to_numpy(float) < 0.05) | (df["deseq2_fdr"].to_numpy(float) < 0.05)
    is_pw_only = is_omni & (~is_de)
    is_both = is_omni & is_de

    ax_a.scatter(x_de[~is_omni], y_pw[~is_omni], s=6, color="#CBD5E1", alpha=0.55, linewidths=0, rasterized=True, label="Background (n=2,010)")
    ax_a.scatter(x_de[is_both], y_pw[is_both], s=24, color=PALETTE["physwave"], edgecolor="white", lw=0.4, zorder=4, label="Omnibus rand. FDR<0.05 + DE (9)")
    ax_a.scatter(x_de[is_pw_only], y_pw[is_pw_only], s=34, color=PALETTE["case"], marker="D", edgecolor="white", lw=0.5, zorder=5, label="Omnibus rand. FDR<0.05, non-DE (2)")

    label_offsets = {
        "MX1": (0.45, 0.35),
        "ATF3": (0.45, -0.45),
        "PLTP": (-1.15, -0.05),
        "MDK": (0.30, 0.30),
        "SPP1": (0.30, -0.45),
        "TOP2A": (0.30, 0.15),
        "HTRA1": (0.30, 0.25),
    }
    for row in df[is_omni].itertuples():
        if row.gene in label_offsets:
            dx, dy = label_offsets[row.gene]
            xv = -np.log10(max(row.edger_p, 1e-12))
            yv = -np.log10(max(row.min_eb_p, 1e-12))
            col = PALETTE["case"] if row.gene in ("MX1", "ATF3") else PALETTE["dark"]
            ax_a.annotate(row.gene, (xv, yv), xytext=(xv + dx, yv + dy), fontsize=5.8, fontweight="bold",
                          color=col, arrowprops=dict(arrowstyle="-", lw=0.5, color="#94A3B8"))
    rho_e = s["spearman_vs_comparators"]["vs_edgeR"]["rho"]
    ax_a.text(0.97, 0.05, f"Spearman ρ = {rho_e:.3f}\nvs. DESpace2 ρ = {s['spearman_vs_comparators']['vs_DESpace2']['rho']:.3f}",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=5.4,
              bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", alpha=0.92))
    ax_a.set_xlabel(r"Paired edgeR mean DE ($-\log_{10} p$)")
    ax_a.set_ylabel(r"PhysWave spatial ($-\log_{10} \min_m p_{\mathrm{EB}}$)")
    ax_a.set_ylim(-0.2, 6.75)
    ax_a.set_title("a   Spatial remodeling vs. mean DE (20 paired pts)", loc="left", fontsize=8.1)
    ax_a.legend(loc="upper left", fontsize=4.9, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92)

    # --- Panel B: All 11 Strict Omnibus Randomization BH-FDR < 0.05 Genes ---
    ax_b = fig.add_subplot(gs[0, 1])
    omni11 = pd.DataFrame(s["top_exact_omnibus_genes"])
    omni11 = omni11[omni11["q_rand"] < 0.05].sort_values("best_eb_t", ascending=True)
    yb = np.arange(len(omni11))
    wl_cols = {250: PALETTE["case"], 600: PALETTE["physwave"], 1400: PALETTE["adj"]}
    bcols = [wl_cols[int(w)] for w in omni11["best_wl_um"]]
    ax_b.barh(yb, omni11["best_eb_t"].to_numpy(float), color=bcols, edgecolor="white", lw=0.4)
    ylabels = [
        f"{r.gene}* ({int(r.best_wl_um)}µm)" if (r.edger_fdr >= 0.05 and r.deseq2_fdr >= 0.05) else f"{r.gene} ({int(r.best_wl_um)}µm)"
        for r in omni11.itertuples()
    ]
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(ylabels, fontsize=6.1)
    ax_b.set_xlabel(r"Paired PhysWave $t_{\mathrm{EB}}$ (LUAD − Pre-invasive)")
    ax_b.set_xlim(0, 8.2)
    ax_b.set_title("b   11 strict omnibus rand. hits (0/11 in DESpace2)", loc="left", fontsize=8.1)

    nmf_c = s["nmf_vs_marker_spearman_rho"]
    ax_b.text(
        0.98, 0.05,
        f"NMF-6 vs. 6-comp. markers:\n  250 µm: ρ = {nmf_c['250']:.3f}\n  600 µm: ρ = {nmf_c['600']:.3f}\n1,400 µm: ρ = {nmf_c['1400']:.3f}\n*Non-DE in edgeR & DESeq2",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.1,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
    )

    # --- Panel C: Method Discovery Counts & Scale–Composition Share ---
    ax_c = fig.add_subplot(gs[1, 0])
    disc = s["discoveries"]
    bars_c = [
        ("PhysWave\nrand. union", disc["physwave_exact_rand_union"], PALETTE["physwave"]),
        ("PhysWave\nEB union", disc["physwave_eb_union"], PALETTE["adj"]),
        ("PhysWave\nEB non-DE", disc["physwave_eb_union_not_in_mean_de"], PALETTE["case"]),
        ("PhysWave\nomni. rand.", disc["physwave_exact_rand_omnibus"], PALETTE["boundary"]),
        ("DESpace2\nQLF (R)", disc["r_sota"]["DESpace2_interaction_QLF"]["n_fdr05"], PALETTE["comp"]),
    ]
    xc = np.arange(len(bars_c))
    vals_c = [b[1] for b in bars_c]
    ax_c.bar(xc, vals_c, width=0.58, color=[b[2] for b in bars_c], edgecolor="white")
    for i, v in enumerate(vals_c):
        ax_c.text(i, v + 2.2, str(v), ha="center", fontsize=6.4, fontweight="bold", color=PALETTE["dark"])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([b[0] for b in bars_c], fontsize=5.9)
    ax_c.set_ylabel("FDR < 0.05 genes (of 2,021)")
    ax_c.set_ylim(0, 108)
    ax_c.set_title("c   Paired spatial discoveries (vs. 93% spot Wilcoxon)", loc="left", fontsize=8.1)

    sc = s["scale_median_comp_share_pct"]
    ax_c.text(
        0.97, 0.93,
        f"Median comp. share:\n250 µm: {sc['250']:.2f}%\n600 µm: {sc['600']:.2f}%\n1,400 µm: {sc['1400']:.2f}%",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
    )

    # --- Panel D: Paired P1 Pre-invasive AAH vs Invasive LUAD Visium Map of MX1 (250 um spatial-only hit) ---
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.14)
    xy_aah, v_aah = _load_gene_map("GSM9226168", "MX1")
    xy_luad, v_luad = _load_gene_map("GSM9226169", "MX1")
    vmax = float(np.percentile(np.concatenate([v_aah, v_luad]), 98))
    vmax = max(vmax, 1.0)

    for idx, (xy, vals, sub_lbl) in enumerate([
        (xy_aah, v_aah, "P1 Pre-invasive (AAH)"),
        (xy_luad, v_luad, "P1 Invasive (LUAD)"),
    ]):
        ax_s = fig.add_subplot(gs_d[0, idx])
        sc_p = ax_s.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="magma", vmin=0.0, vmax=vmax, s=1.4, linewidths=0, rasterized=True)
        ax_s.set_aspect("equal")
        ax_s.invert_yaxis()
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.6)
        ax_s.set_xlabel(sub_lbl, fontsize=6.2, fontweight="bold")
        if idx == 0:
            ax_s.set_title("d   MX1 (250 µm, non-DE) paired maps", loc="left", fontsize=8.1, pad=6)
        if idx == 1:
            cbar = fig.colorbar(sc_p, ax=ax_s, fraction=0.048, pad=0.04, shrink=0.78)
            cbar.set_label("log1p(CP10K)", fontsize=5.2)
            cbar.ax.tick_params(labelsize=5.0)

    save_figure(fig, str(OUT_DIR / "fig6_luad_progression"))
    plt.close(fig)
    print("FIG6_LUAD_SAVED:", OUT_DIR / "fig6_luad_progression.png")


if __name__ == "__main__":
    main()
