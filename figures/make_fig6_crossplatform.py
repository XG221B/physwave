"""Supplementary Figure S4. Scale, replication units, sensitivity and computing costs by cohort."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parents[1]


def result(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


def main():
    apply_pub_style()
    ad = result("ad_gse220442_summary")
    lu = result("v2_cohort5_gse307534_summary")
    x12 = result("xenium_gse348499_summary")
    x44 = result("v2_xenium_full44_summary")
    stereo = result("stereoseq_stds0000056_summary")
    cos = result("cosmx_gse346380_summary")
    naive = {r["cohort"]: r for r in result("phase3_baselines_summary")["platform_table"]}
    ad_omni = result("ad_gse220442_physwave")["methods"]["nugget_p2"]["energy"]["omnibus"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.25))
    fig.subplots_adjust(left=.11, right=.97, top=.93, bottom=.13, wspace=.48, hspace=.60)
    a, b, c, d = axes.ravel()
    ad_share = pd.DataFrame(ad["pathways"]["results"]).groupby("wavelength_um").comp_share.median()*100
    curves = [(ad_share.index, ad_share.values, "Visium AD · 6 pathways", "case", "o"),
              (lu["wavelengths_um"], [lu["scale_median_comp_share_pct"][str(w)] for w in lu["wavelengths_um"]],
               "Visium LUAD · 20 pairs", "boundary", "v")]
    for s, name, col, marker in [(cos, "CosMx · 6 blocks", "comp", "s"),
                                 (stereo, "Stereo-seq · 6 sections", "adj", "^"),
                                 (x12, "Xenium · 12 patients", "physwave", "D")]:
        rows = sorted((r for r in s["scale_comp_share"] if r["group"] == "all"), key=lambda r: r["wavelength_um"])
        curves.append(([r["wavelength_um"] for r in rows],
                       [100*r["comp_share_q10_q25_median_q75_q90"][2] for r in rows], name, col, marker))
    for waves, share, label, color, marker in curves:
        a.plot(waves, share, lw=1.25, ms=3.5, marker=marker, color=PALETTE[color], label=label)
    a.set_xscale("log")
    a.set_xticks([100, 250, 600, 1400], ["100", "250", "600", "1,400"])
    a.set(xlabel="Wavelength (µm)", ylabel="Median composition share (%)", ylim=(-2, 65))
    a.legend(loc="upper left", fontsize=6, handlelength=1.5)
    a.set_title("a   Composition share across scales", loc="left")

    # Scope matches within each row; CosMx labels and comparisons are descriptive.
    cohorts = [("AD\n6 donors", "GSE220442", sum(r["bh"]<.05 for r in ad_omni), len(ad_omni)),
               ("CosMx\n6 blocks", "GSE346380", cos["energy"]["exact_omnibus_bh05"], cos["n_genes"]),
               ("TNBC\n12 patients", "GSE348499", x12["energy"]["exact_omnibus_bh05"], x12["n_genes"]),
               ("Stereo\n6 sections", "STDS0000056", stereo["energy"]["exact_omnibus_bh05"], stereo["n_genes"]),
               ("LUAD\n20 pairs", None, lu["discoveries"]["physwave_exact_rand_omnibus"], lu["n_tested_genes"])]
    positions = np.arange(len(cohorts))
    spot = [100*naive[k]["naive_spot_fdr05"]/naive[k]["naive_spot_n_genes"] if k else
            100*lu["discoveries"]["spot_wilcoxon_first300_tested"]/min(300, lu["n_tested_genes"]) for _, k, _, _ in cohorts]
    grouped = [100*n/total for _, _, n, total in cohorts]
    b.bar(positions-.19, spot, width=.36, color=PALETTE["case"], label="Spot/cell Wilcoxon")
    b.bar(positions+.19, grouped, width=.36, color=PALETTE["physwave"], label="Replicate omnibus")
    for x, value in zip(positions+.19, grouped):
        label = f"{value:.1f}%" if value else "0"
        b.text(x, value+2, label, ha="center", fontsize=6, color=PALETTE["physwave"])
    b.set_xticks(positions, [r[0] for r in cohorts], fontsize=6)
    b.set(ylabel="Genes with BH q < 0.05 (%)", ylim=(0, 125))
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.legend(loc="upper center", fontsize=6, ncol=2, handlelength=1)
    b.set_title("b   Calls by unit of analysis", loc="left")

    for y, name, col, marker in [
            (x44["composition_spearman_rho"], "Xenium · proxy, 44 patients", "adj", "s"),
            ([lu["nmf_vs_marker_spearman_rho"][str(w)] for w in lu["wavelengths_um"]],
             "LUAD · proxy, 20 pairs", "physwave", "o"),
            ([r["spearman_effect"] for r in cos["tile_size_sensitivity"]["correlations"]],
             "CosMx · tile pitch", "boundary", "^")]:
        c.plot(range(3), y, marker=marker, lw=1.4, color=PALETTE[col], label=name)
    c.set_xticks(range(3), ["Fine", "Middle", "Coarse"])
    c.set(ylabel="Effect rank correlation (Spearman ρ)", xlabel="Band within each platform", ylim=(0,1.06))
    c.legend(loc="center left", fontsize=6)
    c.set_title("c   Sensitivity to proxy or pitch", loc="left")

    runs = [(cos["performance"], f"CosMx\n{cos['n_cells']:,} cells"),
            (stereo["performance"], f"Stereo-seq\n{stereo['n_cells']:,} cells"),
            (x44["performance"], f"Xenium\n{x44['totals']['input_cells']:,} cells")]
    bars = d.bar(np.arange(3), [r["wall_seconds"] for r, _ in runs], width=.52, color=PALETTE["physwave"])
    d.set_xticks(np.arange(3), [label for _,label in runs], fontsize=6.5)
    for bar, (r, _) in zip(bars, runs):
        d.annotate(f"{r['wall_seconds']:.0f} s\n{r['peak_rss_gib']:.3f} GiB", (bar.get_x()+bar.get_width()/2,bar.get_height()),
                   xytext=(0,4), textcoords="offset points", ha="center", fontsize=7)
    d.set(ylabel="End-to-end wall time (s)", ylim=(0, max(r["wall_seconds"] for r,_ in runs)*1.28))
    d.set_title("d   Time and peak process memory", loc="left")
    save_figure(fig, str(ROOT / "figures/figs4_crossplatform_synthesis"))
    plt.close(fig)


if __name__ == "__main__":
    main()
