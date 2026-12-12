"""Render verified LaTeX macros for Cohort 6 (GSE278936 prostate cancer ADT) into manuscript/v3_prostate_results.tex."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "v3_prostate_results.tex"


def main() -> None:
    s = json.loads((ROOT / "results" / "v3_cohort6_gse278936_summary.json").read_text(encoding="utf-8"))
    e = json.loads((ROOT / "results" / "v3_cohort6_gse278936_enrichment.json").read_text(encoding="utf-8"))
    d = s["discoveries"]
    r_sota = d["r_sota"]
    share = s["scale_median_comp_share_pct"]["nmf"]
    rho_mk = s["nmf_vs_marker_spearman_rho"]
    rho_tl = s["tampere_vs_leuven_spearman_rho"]

    # Lookup specific Hallmark pathways
    all_pw = {r["pathway"]: r for r in e["all_39_patients"]}
    tamp_pw = {r["pathway"]: r for r in e["tampere_28_patients"]}
    ar_all = all_pw["HALLMARK_ANDROGEN_RESPONSE"]
    ar_tamp = tamp_pw["HALLMARK_ANDROGEN_RESPONSE"]
    chol_all = all_pw["HALLMARK_CHOLESTEROL_HOMEOSTASIS"]
    chol_tamp = tamp_pw["HALLMARK_CHOLESTEROL_HOMEOSTASIS"]
    fa_all = all_pw["HALLMARK_FATTY_ACID_METABOLISM"]

    fields = {
        "PWprPatients": f"{s['n_patients']}",
        "PWprTRNA": f"{s['n_trna']}",
        "PWprNEADT": f"{s['n_neadt']}",
        "PWprTampTRNA": f"{s['n_tampere_trna']}",
        "PWprTampNEADT": f"{s['n_tampere_neadt']}",
        "PWprLeuvNEADT": f"{s['n_leuven_neadt']}",
        "PWprSpots": f"{s['total_spots']:,}",
        "PWprCommonGenes": f"{s['n_common_genes']:,}",
        "PWprTestedGenes": f"{s['n_tested_genes']:,}",
        "PWprPerms": f"{s['permutations']:,}",
        "PWprWall": f"{s['performance']['physwave_wall_seconds']:.1f}",
        "PWprMem": f"{s['performance']['peak_rss_gib']:.2f}",
        "PWprShareFine": f"{share['250']:.2f}",
        "PWprShareMid": f"{share['600']:.2f}",
        "PWprShareCoarse": f"{share['1400']:.2f}",
        "PWprRhoFine": f"{rho_mk['250']:.3f}",
        "PWprRhoMid": f"{rho_mk['600']:.3f}",
        "PWprRhoCoarse": f"{rho_mk['1400']:.3f}",
        "PWprCenterRhoFine": f"{rho_tl['250']:.3f}",
        "PWprCenterRhoMid": f"{rho_tl['600']:.3f}",
        "PWprCenterRhoCoarse": f"{rho_tl['1400']:.3f}",
        "PWprOmni": f"{d['physwave_rand_omnibus']}",
        "PWprBandFine": f"{d['physwave_rand_by_wl']['250']}",
        "PWprBandMid": f"{d['physwave_rand_by_wl']['600']}",
        "PWprBandCoarse": f"{d['physwave_rand_by_wl']['1400']}",
        "PWprBandUnion": f"{d['physwave_rand_union']}",
        "PWprEBUnion": f"{d['physwave_eb_union']}",
        "PWprMkOmni": f"{d['physwave_marker_omnibus']}",
        "PWprMkMid": f"{d['physwave_marker_by_wl']['600']}",
        "PWprMkCoarse": f"{d['physwave_marker_by_wl']['1400']}",
        "PWprCoarseDown": f"{d['coarse_hits_decreased_under_adt']}",
        "PWprCoarseSameTamp": f"{d['coarse_same_direction_tampere']}",
        "PWprCoarseSameLeuv": f"{d['coarse_same_direction_leuven']}",
        "PWprOmniSameTamp": f"{d['omni_same_direction_tampere']}",
        "PWprOmniSameLeuv": f"{d['omni_same_direction_leuven']}",
        "PWprEdge": f"{r_sota['edgeR_QLF']['n_fdr05']:,}",
        "PWprDeseq": f"{r_sota['DESeq2']['n_fdr05']:,}",
        "PWprDomain": f"{r_sota['shared_domain_QLF']['n_fdr05']}",
        "PWprDomainCount": f"{len(r_sota['shared_domain_QLF']['domains'])}",
        "PWprWilcox": f"{d['spot_wilcoxon_first300_tested']}",
        "PWprWilcoxPct": f"{100.0 * d['spot_wilcoxon_first300_tested'] / 300.0:.1f}",
        "PWprSets": f"{e['n_sets_tested']}",
        "PWprPathBH": f"{e['all_39_patients_bh05']}",
        "PWprARq": f"{ar_all['q']:.4f}",
        "PWprARTampP": f"{ar_tamp['p']:.4f}",
        "PWprCholq": f"{chol_all['q']:.4f}",
        "PWprCholTampP": f"{chol_tamp['p']:.4f}",
        "PWprFAq": f"{fa_all['q']:.4f}",
        "PWprMkOnlyMean": f"{d['physwave_marker_omni_not_in_mean_de']}",
    }
    # Build center-stratified Table S9B rows (1,400 um energy differences in 10^-3 units)
    import numpy as np
    import pandas as pd
    npz = np.load(ROOT / "results" / "v3_cohort6_patient_energies.npz", allow_pickle=True)
    df_t = pd.read_csv(ROOT / "results" / "v3_cohort6_gene_tests.tsv", sep="\t").set_index("gene")
    p_genes = npz["genes"].astype(str).tolist()
    p_grps = npz["groups"].astype(str)
    p_ctrs = npz["centers"].astype(str)
    p_vals = npz["nmf_debiased"]
    m_trna = p_grps == "TRNA"
    m_tamp = (p_grps == "NEADT") & (p_ctrs == "Tampere")
    m_leuv = (p_grps == "NEADT") & (p_ctrs == "UZ_Leuven")
    m_all = p_grps == "NEADT"
    strat_genes = ["NCAPD3", "HID1", "KLK2", "SCD", "TP53I11", "FAM174B", "ERLEC1", "KLK3", "C3"]
    strat_rows = []
    for g in strat_genes:
        gi = p_genes.index(g)
        base = float(p_vals[m_trna, gi, 2].mean())
        d_all = (float(p_vals[m_all, gi, 2].mean()) - base) * 1e3
        d_tamp = (float(p_vals[m_tamp, gi, 2].mean()) - base) * 1e3
        d_leuv = (float(p_vals[m_leuv, gi, 2].mean()) - base) * 1e3
        q_o = float(df_t.loc[g, "q_omnibus"])
        q_c = float(df_t.loc[g, "q_1400"])
        strat_rows.append(
            f"\\textit{{{g}}} & ${d_all:+.2f}$ & ${d_tamp:+.2f}$ & ${d_leuv:+.2f}$ & ${q_o:.4f}$ & ${q_c:.4f}$ \\\\"
        )
    fields["PWprStratRows"] = "\n".join(strat_rows)

    lines = ["% Generated by scripts/render_v3_prostate_macros.py from results/v3_cohort6_*.json."]
    for k, v in fields.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(fields)} macros -> {OUT}")


if __name__ == "__main__":
    main()
