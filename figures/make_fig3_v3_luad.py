"""Generate v3 Figure 3: Human Lung Adenocarcinoma Paired Progression (GSE307534, 20 paired patients, 503,991 spots).
Combines cohort-level statistical inference (panels a-d) with direct tissue-level visualization of
mean-DE-invisible MX1 expression and its 1,400 um composition-deconfounded wavelet field in paired Patient P14 (panels e-f).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import physwave as pw
from run_v2_cohort5_luad_gse307534 import load_section_raw, make_nmf_basis
from plot_style import PALETTE, apply_pub_style, save_figure


def _compute_wavelet_field(sec: dict, directory: Path, gene: str, sel_genes: list[str], wl: float = 1400.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    item = load_section_raw(sec, directory=directory)
    g2i = {g: i for i, g in enumerate(item["genes"])}
    col_idx = np.array([g2i[g] for g in sel_genes if g in g2i], dtype=int)
    present_genes = [g for g in sel_genes if g in g2i]
    X_sub = item["X"][:, col_idx].toarray().astype(np.float64)
    lib = item["lib"]
    X_log = np.log1p(X_sub * (10000.0 / lib[:, None]))
    C_nmf = make_nmf_basis(X_log, rank=6, seed=20261127)

    gi = present_genes.index(gene)
    y = X_log[:, gi]

    bank = pw.filter_bank(item["mesh"], [wl])
    v_y = pw.apply_bank(bank, y[:, None])[0][:, 0]
    v_C = pw.apply_bank(bank, C_nmf)[0]
    u_svd, s_svd, _ = np.linalg.svd(v_C, full_matrices=False)
    U = u_svd[:, s_svd > 1e-10 * s_svd.max()] if len(s_svd) and s_svd.max() > 0 else np.zeros((len(v_y), 0))
    u_adj = v_y - U @ (U.T @ v_y)
    xy_mm = item["xy_um"] / 1000.0
    xy_mm = xy_mm - xy_mm.min(axis=0)
    return xy_mm, y, np.abs(u_adj)


def main() -> None:
    apply_pub_style()
    summary = json.loads((ROOT / "results/v2_cohort5_gse307534_summary.json").read_bytes())
    manifest = json.loads((ROOT / "results/v2_cohort5_gse307534_manifest.json").read_bytes())
    table = pd.DataFrame(summary["per_gene_table"]).set_index("gene")
    primary = table.q_rand < 0.05
    domain = table.domain_qlf_fdr < 0.05

    with np.load(ROOT / "results/v2_cohort5_paired_effects.npz") as effects:
        waves = effects["wavelengths_um"].astype(int)
        sel_genes = effects["genes"].astype(str).tolist()
        diff_postn = effects["differences"][:, sel_genes.index("POSTN"), :]

    # Paired Patient P14 sections (pre-invasive vs invasive) for MX1 tissue visualization
    p14_secs = [s for s in manifest["sections"] if s["patient_id"] == "P14"]
    sec_pre = next(s for s in p14_secs if s["group"] == "Preinvasive")
    sec_inv = next(s for s in p14_secs if s["group"] == "LUAD")
    xy_pre, y_pre, u_pre = _compute_wavelet_field(sec_pre, ROOT / "data/processed/GSE307534" / sec_pre["gsm"], "MX1", sel_genes)
    xy_inv, y_inv, u_inv = _compute_wavelet_field(sec_inv, ROOT / "data/processed/GSE307534" / sec_inv["gsm"], "MX1", sel_genes)

    fig = plt.figure(figsize=(8.0, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15], hspace=0.46, wspace=0.38)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 0])
    d = fig.add_subplot(gs[1, 1])

    # --- Panel A: Spatial vs Mean-expression tests ---
    for mask, label, col, size in [(~primary, "Other tested genes", "#CBD5E1", 6),
                                   (primary, "Omnibus BH q < 0.05 (n=13)", PALETTE["physwave"], 22)]:
        a.scatter(-np.log10(table.loc[mask, "edger_p"].clip(lower=1e-30)),
                  -np.log10(table.loc[mask, "p_rand"]), color=col, s=size, lw=0, label=label)
    for gname, (dx, dy) in [("MX1", (-28, -11)), ("ATF3", (6, 4)), ("POSTN", (8, -9))]:
        if gname in table.index:
            gx = -np.log10(max(float(table.loc[gname, "edger_p"]), 1e-30))
            gy = -np.log10(max(float(table.loc[gname, "p_rand"]), 1e-8))
            a.annotate(gname, (gx, gy), xytext=(dx, dy), textcoords="offset points",
                       fontsize=6.2, fontstyle="italic", color="#0F172A",
                       arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))
    a.set(xlabel="Paired edgeR mean expression (−log₁₀ p)", ylabel="Paired spatial omnibus (−log₁₀ p)")
    a.legend(loc="lower right", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    a.set_title("a   Spatial omnibus vs. mean DE (2,021 genes)", loc="left", fontsize=8.3)

    # --- Panel B: POSTN across wavelengths in 20 paired patients ---
    xs = np.arange(len(waves))
    for patient in diff_postn:
        b.plot(xs, patient, color="#A7B6BD", alpha=0.68, lw=0.6, marker=".", ms=2.5)
    b.plot(xs, np.median(diff_postn, axis=0), color=PALETTE["physwave"], lw=2.0, marker="o", ms=4.5, label="Patient median")
    b.axhline(0, color=PALETTE["neutral"], lw=0.7, ls="--")
    b.set_xticks(xs, [f"{w:,}" for w in waves])
    b.set(xlabel="Physical wavelength (µm)", ylabel="Invasive − pre-invasive energy")
    b.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    b.set_title("b   POSTN macro-scale shift (20 pairs)", loc="left", fontsize=8.3)

    # --- Panel C: Band and across-band discoveries ---
    disc = summary["discoveries"]
    counts = [disc["physwave_exact_rand_by_wl"][str(w)] for w in waves] + [int(primary.sum())]
    names = [f"{w:,} µm" for w in waves] + ["Omnibus"]
    bars = c.bar(np.arange(4), counts, width=0.56, color=[PALETTE["control"]] * 3 + [PALETTE["physwave"]], edgecolor="white")
    c.bar_label(bars, padding=2, fontsize=6.8, fontweight="bold")
    c.set_xticks(np.arange(4), names, fontsize=6.8)
    c.set_ylim(0, max(counts) * 1.24)
    c.set_ylabel("Discoveries at BH q < 0.05")
    c.set_title("c   Millimeter-scale remodeling gradient", loc="left", fontsize=8.3)

    # --- Panel D: Agreement with paired shared-domain QLF ---
    mat = np.array([[np.sum(primary & domain), np.sum(primary & ~domain)],
                    [np.sum(~primary & domain), np.sum(~primary & ~domain)]])
    d.pcolormesh(np.arange(3), np.arange(3), np.full((2, 2), 0.12), cmap="Blues", vmin=0, vmax=1, edgecolors="white", linewidth=2)
    for i, j in np.ndindex(2, 2):
        d.text(j + 0.5, i + 0.5, f"{mat[i, j]:,}", ha="center", va="center", size=10.5, fontweight="bold", color="#0F172A")
    d.set(xticks=[0.5, 1.5], yticks=[0.5, 1.5], xlabel="Shared-domain interaction (edgeR)", ylabel="PhysWave omnibus", ylim=(2, 0))
    d.set_xticklabels(["q < 0.05", "q ≥ 0.05"], fontsize=7.0)
    d.set_yticklabels(["q < 0.05", "q ≥ 0.05"], fontsize=7.0)
    d.set_title("d   Overlap with shared-domain QLF", loc="left", fontsize=8.3)
    for spine in d.spines.values():
        spine.set_visible(False)
    d.tick_params(length=0)

    # --- Panels E & F: Direct Tissue Visualization for Paired Patient P14 (MX1, mean-DE-invisible) ---
    sub_e = gs[2, 0].subgridspec(1, 2, wspace=0.08)
    sub_f = gs[2, 1].subgridspec(1, 2, wspace=0.08)

    vmax_y = float(np.percentile(np.concatenate([y_pre, y_inv]), 99.0))
    vmax_u = float(np.percentile(np.concatenate([u_pre, u_inv]), 99.0))

    for idx, (xy, vals, sub_lbl) in enumerate([(xy_pre, y_pre, f"P14 {sec_pre['stage']}"), (xy_inv, y_inv, "P14 Invasive LUAD")]):
        ax = fig.add_subplot(sub_e[0, idx])
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="viridis", vmin=0, vmax=max(vmax_y, 1e-6), s=1.0, linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.6)
        ax.set_xlabel(sub_lbl, fontsize=6.5, labelpad=3)
        if idx == 0:
            ax.set_title("e   MX1 log₁p(CP10K) in paired tissue", loc="left", fontsize=8.1)
    cb_e = fig.colorbar(sc, ax=fig.axes[-2:], fraction=0.035, pad=0.02, shrink=0.82)
    cb_e.ax.tick_params(labelsize=5.5)

    for idx, (xy, vals, sub_lbl) in enumerate([(xy_pre, u_pre, f"P14 {sec_pre['stage']}"), (xy_inv, u_inv, "P14 Invasive LUAD")]):
        ax = fig.add_subplot(sub_f[0, idx])
        sc2 = ax.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="magma", vmin=0, vmax=max(vmax_u, 1e-6), s=1.0, linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.6)
        ax.set_xlabel(sub_lbl, fontsize=6.5, labelpad=3)
        if idx == 0:
            ax.set_title("f   Deconfounded 1,400 µm wavelet |u|", loc="left", fontsize=8.1)
    cb_f = fig.colorbar(sc2, ax=fig.axes[-2:], fraction=0.035, pad=0.02, shrink=0.82)
    cb_f.ax.tick_params(labelsize=5.5)

    save_figure(fig, str(ROOT / "figures/fig3_v3_luad_progression"))
    plt.close(fig)
    print("FIG3_V3_SAVED:", ROOT / "figures/fig3_v3_luad_progression.png")


if __name__ == "__main__":
    main()
