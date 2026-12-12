"""Generate v3 Figure 4: Human Prostate Cancer Neoadjuvant ADT Spatial Remodeling (GSE278936, 39 patients).
Combines cohort-level statistical inference (panels a-d) with direct same-hospital Tampere tissue visualization
of complement C3 expression and its 1,400 um composition-deconfounded wavelet field (panels e-f).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import physwave as pw
from run_v2_cohort5_luad_gse307534 import load_section_raw, make_nmf_basis
from plot_style import PALETTE, apply_pub_style, save_figure

RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def _nice_pathway(name: str) -> str:
    s = name.removeprefix("HALLMARK_").replace("_", " ").lower()
    for k, v in [("tnfa", "TNF-α"), ("nfkb", "NF-κB"), ("mtorc1", "mTORC1"),
                 ("kras", "KRAS"), ("uv ", "UV "), ("il6", "IL-6"), ("jak", "JAK"), ("stat3", "STAT3")]:
        s = s.replace(k, v)
    return s[0].upper() + s[1:]


def _compute_wavelet_field(sec: dict, gene: str, sel_genes: list[str], wl: float = 1400.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    item = load_section_raw(sec, directory=ROOT / "data/processed/GSE278936" / sec["gsm"])
    g2i = {g: i for i, g in enumerate(item["genes"])}
    col_idx = np.array([g2i[g] for g in sel_genes if g in g2i], dtype=int)
    present_genes = [g for g in sel_genes if g in g2i]
    X_sub = item["X"][:, col_idx].toarray().astype(np.float64)
    lib = item["lib"]
    X_log = np.log1p(X_sub * (10000.0 / lib[:, None]))
    C_nmf = make_nmf_basis(X_log, rank=6, seed=20261212)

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
    summary = json.loads((RES_DIR / "v3_cohort6_gse278936_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((RES_DIR / "v3_cohort6_gse278936_manifest.json").read_text(encoding="utf-8"))
    enrich = json.loads((RES_DIR / "v3_cohort6_gse278936_enrichment.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RES_DIR / "v3_cohort6_gene_tests.tsv", sep="\t")
    npz = np.load(RES_DIR / "v3_cohort6_patient_energies.npz", allow_pickle=True)

    sel_genes = npz["genes"].astype(str).tolist()
    groups = npz["groups"].astype(str)
    centers = npz["centers"].astype(str)
    vals = npz["nmf_debiased"]
    is_neadt = groups == "NEADT"
    tamp = centers == "Tampere"
    leuv = (groups == "TRNA") | (centers == "UZ_Leuven")

    diff_tamp_1400 = vals[tamp & is_neadt, :, 2].mean(axis=0) - vals[tamp & (~is_neadt), :, 2].mean(axis=0)
    diff_leuv_1400 = vals[leuv & is_neadt, :, 2].mean(axis=0) - vals[leuv & (~is_neadt), :, 2].mean(axis=0)

    # Same-hospital Tampere tissue pair for C3 (TRNA_16 vs NEADT_9)
    sec_trna = next(s for s in manifest["samples"] if s["patient_id"] == "TRNA_16")
    sec_neadt = next(s for s in manifest["samples"] if s["patient_id"] == "NEADT_9")
    xy_t0, y_t0, u_t0 = _compute_wavelet_field(sec_trna, "C3", sel_genes)
    xy_t1, y_t1, u_t1 = _compute_wavelet_field(sec_neadt, "C3", sel_genes)

    fig = plt.figure(figsize=(8.0, 8.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15], hspace=0.46, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A: Scale-resolved discoveries (NMF-6 & Marker-6) vs Shared-Domain QLF (=0) ---
    disc = summary["discoveries"]
    cats = ["250 µm", "600 µm", "1,400 µm", "Omnibus", "Domain\nQLF"]
    nmf_counts = [
        disc["physwave_rand_by_wl"]["250"],
        disc["physwave_rand_by_wl"]["600"],
        disc["physwave_rand_by_wl"]["1400"],
        disc["physwave_rand_omnibus"],
        0,
    ]
    mk_counts = [
        disc["physwave_marker_by_wl"]["250"],
        disc["physwave_marker_by_wl"]["600"],
        disc["physwave_marker_by_wl"]["1400"],
        disc["physwave_marker_omnibus"],
        disc["r_sota"]["shared_domain_QLF"]["n_fdr05"],
    ]
    xa = np.arange(len(cats))
    w = 0.36
    b1 = ax_a.bar(xa[:4] - w / 2, nmf_counts[:4], width=w, color=PALETTE["physwave"], edgecolor="white", label="PhysWave (NMF-6)")
    b2 = ax_a.bar(xa[:4] + w / 2, mk_counts[:4], width=w, color=PALETTE["adj"], edgecolor="white", label="PhysWave (6-marker)")
    ax_a.bar(xa[4], mk_counts[4], width=0.45, color=PALETTE["case"], edgecolor="white", label="Shared-domain QLF")
    for bar, v in zip(b1, nmf_counts[:4]):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 1.2, str(v), ha="center", va="bottom", fontsize=6.4, color=PALETTE["physwave"], fontweight="bold")
    for bar, v in zip(b2, mk_counts[:4]):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 1.2, str(v), ha="center", va="bottom", fontsize=6.4, color=PALETTE["adj"], fontweight="bold")
    ax_a.text(xa[4], 1.8, "0\n(2 domains\nleft)", ha="center", va="bottom", fontsize=5.8, color=PALETTE["case"], fontweight="bold")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats, fontsize=6.7)
    ax_a.set_ylabel("Discoveries at BH q < 0.05")
    ax_a.set_ylim(0, max(mk_counts) * 1.36)
    ax_a.set_title("a   Macro-scale ADT remodeling vs. domain QLF", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper left", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel B: Pseudobulk edgeR vs PhysWave Spatial Omnibus ---
    x_pb = -np.log10(np.clip(df["edger_fdr"].to_numpy(float), 1e-12, 1.0))
    y_pw = -np.log10(np.clip(df["p_omnibus"].to_numpy(float), 1e-6, 1.0))
    is_omni = df["q_omnibus"].to_numpy(float) < 0.05
    is_coarse = (df["q_1400"].to_numpy(float) < 0.05) & (~is_omni)
    ax_b.scatter(x_pb[~is_omni & ~is_coarse], y_pw[~is_omni & ~is_coarse], s=7, color="#CBD5E1", alpha=0.65, edgecolors="none", label="Other genes")
    ax_b.scatter(x_pb[is_coarse], y_pw[is_coarse], s=18, color=PALETTE["adj"], alpha=0.85, edgecolors="white", lw=0.4, label=f"1,400 µm only (n={int(is_coarse.sum())})")
    ax_b.scatter(x_pb[is_omni], y_pw[is_omni], s=26, color=PALETTE["physwave"], alpha=0.95, edgecolors="white", lw=0.5, zorder=4, label=f"Omnibus BH<0.05 (n={int(is_omni.sum())})")
    ax_b.axvline(-np.log10(0.05), color="#64748B", ls="--", lw=0.8)
    top_df = df[is_omni].sort_values("p_omnibus").head(7)
    custom_offsets = {
        "NCAPD3": (-32, -14),
        "SCD": (-10, 8),
        "HID1": (8, 3),
        "KLK2": (-34, 5),
        "TP53I11": (-38, -11),
        "ERLEC1": (-16, 8),
        "FAM174B": (-46, -12),
    }
    for _, row in top_df.iterrows():
        gx = -np.log10(max(float(row["edger_fdr"]), 1e-12))
        gy = -np.log10(max(float(row["p_omnibus"]), 1e-6))
        dx, dy = custom_offsets.get(str(row["gene"]), (6, 4))
        ax_b.annotate(row["gene"], (gx, gy), xytext=(dx, dy), textcoords="offset points",
                      fontsize=5.9, fontstyle="italic", color="#0F172A",
                      arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))
    ax_b.set_xlabel(r"Pseudobulk edgeR $-\log_{10}(\mathrm{FDR})$")
    ax_b.set_ylabel(r"PhysWave exact omnibus $-\log_{10}(p)$")
    ax_b.set_title("b   Spatial omnibus vs. pseudobulk mean DE", loc="left", fontsize=8.3)
    ax_b.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Cross-Center Concordance ---
    is_1400 = df["q_1400"].to_numpy(float) < 0.05
    ax_c.axhline(0, color="#94A3B8", ls="--", lw=0.7)
    ax_c.axvline(0, color="#94A3B8", ls="--", lw=0.7)
    ax_c.scatter(diff_tamp_1400[~is_1400] * 1e3, diff_leuv_1400[~is_1400] * 1e3, s=6, color="#CBD5E1", alpha=0.55, edgecolors="none")
    ax_c.scatter(diff_tamp_1400[is_1400] * 1e3, diff_leuv_1400[is_1400] * 1e3, s=24, color=PALETTE["physwave"], edgecolors="white", lw=0.5, zorder=4, label=f"1,400 µm BH<0.05 (n={int(is_1400.sum())})")
    label_offsets = {"KLK2": (-24, 6), "KLK3": (-22, 6), "SCD": (-22, 5), "HID1": (5, 4), "NCAPD3": (-20, -12), "C3": (5, -8)}
    for gname, (dx, dy) in label_offsets.items():
        idx_arr = np.where(df["gene"].to_numpy() == gname)[0]
        if len(idx_arr):
            i = int(idx_arr[0])
            ax_c.annotate(gname, (diff_tamp_1400[i] * 1e3, diff_leuv_1400[i] * 1e3),
                          xytext=(dx, dy), textcoords="offset points", fontsize=5.9, fontstyle="italic", color="#0F172A")
    ax_c.set_ylim(-32, 62)
    rho_1400 = summary["tampere_vs_leuven_spearman_rho"]["1400"]
    same_t = disc["coarse_same_direction_tampere"]
    same_l = disc["coarse_same_direction_leuven"]
    ax_c.text(0.04, 0.94, f"Genome-wide ρ = {rho_1400:.2f}\nSame sign: {same_t}/{int(is_1400.sum())} Tampere,\n{same_l}/{int(is_1400.sum())} UZ Leuven",
              transform=ax_c.transAxes, va="top", fontsize=5.9,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))
    ax_c.set_xlabel(r"Tampere same-hospital $\Delta E_{1400}$ ($\times 10^{-3}$)")
    ax_c.set_ylabel(r"UZ Leuven $\Delta E_{1400}$ ($\times 10^{-3}$)")
    ax_c.set_title("c   Cross-hospital & regimen concordance", loc="left", fontsize=8.3)
    ax_c.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel D: Self-Contained Hallmark Pathway Remodeling ---
    top_paths = enrich["all_39_patients"][:8][::-1]
    tamp_lookup = {r["pathway"]: r["p"] for r in enrich["tampere_28_patients"]}
    yp = np.arange(len(top_paths))
    q_vals = [-np.log10(max(r["q"], 1e-6)) for r in top_paths]
    labels = [_nice_pathway(r["pathway"]) for r in top_paths]
    bars = ax_d.barh(yp, q_vals, height=0.62, color=PALETTE["physwave"], alpha=0.88, edgecolor="white")
    ax_d.axvline(-np.log10(0.05), color="#64748B", ls="--", lw=0.85)
    for bar, r in zip(bars, top_paths):
        tp = tamp_lookup.get(r["pathway"], 1.0)
        star = f"  (Tamp. p={tp:.3f})" if tp < 0.05 else ""
        ax_d.text(bar.get_width() + 0.06, bar.get_y() + bar.get_height() / 2, f"q={r['q']:.4f}{star}",
                  va="center", ha="left", fontsize=5.5, color="#1E293B")
    ax_d.set_yticks(yp)
    ax_d.set_yticklabels(labels, fontsize=6.3)
    ax_d.set_xlabel(r"Self-contained patient test $-\log_{10}(\mathrm{BH}\,q)$")
    ax_d.set_xlim(0, max(q_vals) * 1.92)
    ax_d.set_title("d   Hallmark spatial remodeling (39 patients)", loc="left", fontsize=8.3)

    # --- Panels E & F: Direct Same-Hospital Tampere Tissue Maps for Complement C3 ---
    sub_e = gs[2, 0].subgridspec(1, 2, wspace=0.08)
    sub_f = gs[2, 1].subgridspec(1, 2, wspace=0.08)

    vmax_y = float(np.percentile(np.concatenate([y_t0, y_t1]), 99.0))
    vmax_u = float(np.percentile(np.concatenate([u_t0, u_t1]), 99.0))

    for idx, (xy, vals_p, sub_lbl) in enumerate([(xy_t0, y_t0, "TRNA_16 (Tampere)"), (xy_t1, y_t1, "NEADT_9 (Tampere)")]):
        ax = fig.add_subplot(sub_e[0, idx])
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=vals_p, cmap="viridis", vmin=0, vmax=max(vmax_y, 1e-6), s=2.2, linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.6)
        ax.set_xlabel(sub_lbl, fontsize=6.5, labelpad=3)
        if idx == 0:
            ax.set_title("e   C3 log₁p(CP10K) (same hospital)", loc="left", fontsize=8.1)
    cb_e = fig.colorbar(sc, ax=fig.axes[-2:], fraction=0.035, pad=0.02, shrink=0.82)
    cb_e.ax.tick_params(labelsize=5.5)

    for idx, (xy, vals_p, sub_lbl) in enumerate([(xy_t0, u_t0, "TRNA_16 (Tampere)"), (xy_t1, u_t1, "NEADT_9 (Tampere)")]):
        ax = fig.add_subplot(sub_f[0, idx])
        sc2 = ax.scatter(xy[:, 0], xy[:, 1], c=vals_p, cmap="magma", vmin=0, vmax=max(vmax_u, 1e-6), s=2.2, linewidths=0, rasterized=True)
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

    save_figure(fig, str(OUT_DIR / "fig4_v3_prostate_adt"))
    plt.close(fig)
    print("FIG4_V3_SAVED:", OUT_DIR / "fig4_v3_prostate_adt.png")


if __name__ == "__main__":
    main()
