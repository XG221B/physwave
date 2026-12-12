"""Generate v3 Figure 4: Human Prostate Cancer Neoadjuvant ADT Spatial Remodeling (GSE278936, 39 patients).
Reads 100% real measured outputs from results/v3_cohort6_*.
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


def _nice_pathway(name: str) -> str:
    s = name.removeprefix("HALLMARK_").replace("_", " ").lower()
    for k, v in [("tnfa", "TNF-α"), ("nfkb", "NF-κB"), ("mtorc1", "mTORC1"),
                 ("kras", "KRAS"), ("uv ", "UV "), ("il6", "IL-6"), ("jak", "JAK"), ("stat3", "STAT3")]:
        s = s.replace(k, v)
    return s[0].upper() + s[1:]


def main() -> None:
    apply_pub_style()
    summary = json.loads((RES_DIR / "v3_cohort6_gse278936_summary.json").read_text(encoding="utf-8"))
    enrich = json.loads((RES_DIR / "v3_cohort6_gse278936_enrichment.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RES_DIR / "v3_cohort6_gene_tests.tsv", sep="\t")
    npz = np.load(RES_DIR / "v3_cohort6_patient_energies.npz", allow_pickle=True)

    groups = npz["groups"].astype(str)
    centers = npz["centers"].astype(str)
    vals = npz["nmf_debiased"]  # (39, G, 3)
    is_neadt = groups == "NEADT"
    tamp = centers == "Tampere"
    leuv = (groups == "TRNA") | (centers == "UZ_Leuven")

    diff_tamp_1400 = vals[tamp & is_neadt, :, 2].mean(axis=0) - vals[tamp & (~is_neadt), :, 2].mean(axis=0)
    diff_leuv_1400 = vals[leuv & is_neadt, :, 2].mean(axis=0) - vals[leuv & (~is_neadt), :, 2].mean(axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(7.9, 6.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10, wspace=0.38, hspace=0.44)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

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
    b3 = ax_a.bar(xa[4], mk_counts[4], width=0.45, color=PALETTE["case"], edgecolor="white", label="Shared-domain QLF")
    for bar, v in zip(b1, nmf_counts[:4]):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 1.2, str(v), ha="center", va="bottom", fontsize=6.4, color=PALETTE["physwave"], fontweight="bold")
    for bar, v in zip(b2, mk_counts[:4]):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 1.2, str(v), ha="center", va="bottom", fontsize=6.4, color=PALETTE["adj"], fontweight="bold")
    ax_a.text(xa[4], 1.8, "0\n(2 domains\nleft)", ha="center", va="bottom", fontsize=6.0, color=PALETTE["case"], fontweight="bold")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats, fontsize=6.8)
    ax_a.set_ylabel("Discoveries at BH q < 0.05")
    ax_a.set_ylim(0, max(mk_counts) * 1.24)
    ax_a.set_title("a   Macro-scale ADT remodeling vs. domain QLF", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel B: Pseudobulk edgeR vs PhysWave Spatial Omnibus ---
    x_pb = -np.log10(np.clip(df["edger_fdr"].to_numpy(float), 1e-12, 1.0))
    y_pw = -np.log10(np.clip(df["p_omnibus"].to_numpy(float), 1e-6, 1.0))
    is_omni = df["q_omnibus"].to_numpy(float) < 0.05
    is_coarse = (df["q_1400"].to_numpy(float) < 0.05) & (~is_omni)
    ax_b.scatter(x_pb[~is_omni & ~is_coarse], y_pw[~is_omni & ~is_coarse], s=7, color="#CBD5E1", alpha=0.65, edgecolors="none", label="Other genes")
    ax_b.scatter(x_pb[is_coarse], y_pw[is_coarse], s=18, color=PALETTE["adj"], alpha=0.85, edgecolors="white", lw=0.4, label=f"1,400 µm only (n={int(is_coarse.sum())})")
    ax_b.scatter(x_pb[is_omni], y_pw[is_omni], s=26, color=PALETTE["physwave"], alpha=0.95, edgecolors="white", lw=0.5, zorder=4, label=f"Omnibus BH<0.05 (n={int(is_omni.sum())})")
    ax_b.axvline(-np.log10(0.05), color="#64748B", ls="--", lw=0.8)
    # Annotate top genes
    top_df = df[is_omni].sort_values("p_omnibus").head(7)
    offsets = [(-44, -4), (6, 4), (-38, 6), (6, -9), (-34, -8), (6, 7), (-36, 2)]
    for (_, row), (dx, dy) in zip(top_df.iterrows(), offsets):
        gx = -np.log10(max(float(row["edger_fdr"]), 1e-12))
        gy = -np.log10(max(float(row["p_omnibus"]), 1e-6))
        ax_b.annotate(row["gene"], (gx, gy), xytext=(dx, dy), textcoords="offset points",
                      fontsize=6.0, fontstyle="italic", color="#0F172A",
                      arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))
    ax_b.set_xlabel(r"Pseudobulk edgeR $-\log_{10}(\mathrm{FDR})$")
    ax_b.set_ylabel(r"PhysWave exact omnibus $-\log_{10}(p)$")
    ax_b.set_title("b   Spatial omnibus vs. pseudobulk mean DE", loc="left", fontsize=8.3)
    ax_b.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Cross-Center Concordance (Tampere same-hospital vs UZ Leuven, 1,400 um) ---
    is_1400 = df["q_1400"].to_numpy(float) < 0.05
    ax_c.axhline(0, color="#94A3B8", ls="--", lw=0.7)
    ax_c.axvline(0, color="#94A3B8", ls="--", lw=0.7)
    ax_c.scatter(diff_tamp_1400[~is_1400] * 1e3, diff_leuv_1400[~is_1400] * 1e3, s=6, color="#CBD5E1", alpha=0.55, edgecolors="none")
    ax_c.scatter(diff_tamp_1400[is_1400] * 1e3, diff_leuv_1400[is_1400] * 1e3, s=24, color=PALETTE["physwave"], edgecolors="white", lw=0.5, zorder=4, label=f"1,400 µm BH<0.05 (n={int(is_1400.sum())})")
    # Label a few canonical AR targets
    label_offsets = {"KLK2": (-24, 6), "KLK3": (-22, 6), "SCD": (-22, 5), "HID1": (5, 4), "NCAPD3": (-20, -12)}
    for gname, (dx, dy) in label_offsets.items():
        idx_arr = np.where(df["gene"].to_numpy() == gname)[0]
        if len(idx_arr):
            i = int(idx_arr[0])
            ax_c.annotate(gname, (diff_tamp_1400[i] * 1e3, diff_leuv_1400[i] * 1e3),
                          xytext=(dx, dy), textcoords="offset points", fontsize=6.0, fontstyle="italic", color="#0F172A")
    ax_c.set_ylim(-32, 62)
    rho_1400 = summary["tampere_vs_leuven_spearman_rho"]["1400"]
    same_t = disc["coarse_same_direction_tampere"]
    same_l = disc["coarse_same_direction_leuven"]
    ax_c.text(0.04, 0.94, f"Genome-wide ρ = {rho_1400:.2f}\nSame sign: {same_t}/{int(is_1400.sum())} Tampere,\n{same_l}/{int(is_1400.sum())} UZ Leuven",
              transform=ax_c.transAxes, va="top", fontsize=6.0,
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
    ax_d.axvline(-np.log10(0.05), color="#64748B", ls="--", lw=0.85, label="BH q = 0.05")
    for bar, r in zip(bars, top_paths):
        tp = tamp_lookup.get(r["pathway"], 1.0)
        star = f"  (Tampere p={tp:.3f})" if tp < 0.05 else ""
        ax_d.text(bar.get_width() + 0.06, bar.get_y() + bar.get_height() / 2, f"q={r['q']:.4f}{star}",
                  va="center", ha="left", fontsize=5.6, color="#1E293B")
    ax_d.set_yticks(yp)
    ax_d.set_yticklabels(labels, fontsize=6.4)
    ax_d.set_xlabel(r"Self-contained patient test $-\log_{10}(\mathrm{BH}\,q)$")
    ax_d.set_xlim(0, max(q_vals) * 1.85)
    ax_d.set_title("d   Hallmark spatial remodeling (39 patients)", loc="left", fontsize=8.3)

    save_figure(fig, str(OUT_DIR / "fig4_v3_prostate_adt"))
    plt.close(fig)
    print("FIG4_V3_SAVED:", OUT_DIR / "fig4_v3_prostate_adt.png")


if __name__ == "__main__":
    main()
