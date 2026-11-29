"""Paired GSE307534 results at the patient, gene and wavelength levels."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parents[1]


def main():
    apply_pub_style()
    summary = json.loads((ROOT / "results/v2_cohort5_gse307534_summary.json").read_bytes())
    table = pd.DataFrame(summary["per_gene_table"]).set_index("gene")
    primary = table.q_rand < .05
    domain = table.domain_qlf_fdr < .05
    with np.load(ROOT / "results/v2_cohort5_paired_effects.npz") as effects:
        waves = effects["wavelengths_um"].astype(int)
        gene = "POSTN"
        diff = effects["differences"][:, list(effects["genes"]).index(gene), :]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    fig.subplots_adjust(left=.10, right=.97, bottom=.12, top=.92, wspace=.40, hspace=.57)
    a, b, c, d = axes.ravel()

    for mask, label, col, size in [(~primary, "Other tested genes", "#BFC7CC", 5),
                                   (primary, "Omnibus BH q < 0.05", PALETTE["physwave"], 17)]:
        a.scatter(-np.log10(table.loc[mask, "edger_p"].clip(lower=1e-30)),
                  -np.log10(table.loc[mask, "p_rand"]), color=col, s=size, lw=0, label=label)
    a.set(xlabel="Paired edgeR mean expression (−log₁₀ p)", ylabel="Paired spatial omnibus (−log₁₀ p)")
    a.legend(loc="upper left", fontsize=6)
    a.set_title("a   Spatial and mean-expression tests", loc="left")

    xs = np.arange(len(waves))
    for patient in diff:
        b.plot(xs, patient, color="#A7B6BD", alpha=.72, lw=.55, marker=".", ms=2.4)
    b.plot(xs, np.median(diff, axis=0), color=PALETTE["physwave"], lw=2, marker="o", ms=4,
           label="Patient median")
    b.axhline(0, color=PALETTE["neutral"], lw=.65, ls="--")
    b.set_xticks(xs, [f"{w:,}" for w in waves])
    b.set(xlabel="Wavelength (µm)", ylabel="Invasive − pre-invasive band energy")
    b.legend(loc="best", fontsize=6)
    b.set_title(f"b   {gene} in {len(diff)} paired patients", loc="left")

    disc = summary["discoveries"]
    counts = [disc["physwave_exact_rand_by_wl"][str(w)] for w in waves]
    names = [f"{w:,} µm" for w in waves] + ["Omnibus"]
    counts += [int(primary.sum())]
    bars = c.bar(np.arange(4), counts, width=.57, color=[PALETTE["control"]]*3+[PALETTE["physwave"]])
    c.bar_label(bars, padding=3, fontsize=7)
    c.set_xticks(np.arange(4), names)
    c.set_ylim(0, max(counts+[1])*1.23)
    c.set_ylabel("Genes with BH q < 0.05")
    c.set_title("c   Band and across-band tests", loc="left")

    mat = np.array([[np.sum(primary & domain), np.sum(primary & ~domain)],
                    [np.sum(~primary & domain), np.sum(~primary & ~domain)]])
    d.pcolormesh(np.arange(3), np.arange(3), np.full((2, 2), .12),
                 cmap="Blues", vmin=0, vmax=1, edgecolors="white", linewidth=2)
    for i, j in np.ndindex(2, 2):
        d.text(j+.5, i+.5, f"{mat[i,j]:,}", ha="center", va="center", size=11)
    d.set(xticks=[.5, 1.5], yticks=[.5, 1.5], xlabel="Shared-domain interaction (edgeR)",
          ylabel="PhysWave omnibus", ylim=(2, 0))
    d.set_xticklabels(["q < 0.05", "q ≥ 0.05"])
    d.set_yticklabels(["q < 0.05", "q ≥ 0.05"])
    d.set_title("d   Agreement on the tested genes", loc="left")
    for spine in d.spines.values():
        spine.set_visible(False)
    d.tick_params(length=0)

    save_figure(fig, str(ROOT / "figures/fig6_luad_progression"))
    plt.close(fig)


if __name__ == "__main__":
    main()
