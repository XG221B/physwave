"""Render the revision's numerical LaTeX fields and tables from the measured outputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript/v2_results.tex"


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


def pathway_name(name):
    words = name.removeprefix("HALLMARK_").replace("_", " ").lower()
    for key, label in [("tnfa", r"TNF$\alpha$"), ("nfkb", "NF-kB"), ("alpha", r"$\alpha$"),
                       ("gamma", r"$\gamma$"), ("myc", "MYC"), ("e2f", "E2F"),
                       ("mtorc1", "mTORC1"), ("dna", "DNA"), ("g2m", "G2/M"),
                       ("pi3k", "PI3K"), ("akt", "AKT"), ("mtor ", "mTOR ")]:
        words = words.replace(key, label)
    return words[0].upper() + words[1:]


def p_tex(x):
    if x >= .001:
        return f"{x:.4f}"
    mantissa, exponent = f"{x:.2e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def fields():
    lu = read("v2_cohort5_gse307534_summary")
    paths = read("v2_cohort5_gse307534_enrichment")
    matched = read("v2_despace2_full_ablation")
    sim = matched["summary"]
    followup = read("v2_despace16_strict_null")["summary"]
    comparisons = read("v2_r_sota_benchmark")
    real = comparisons["ad_gse220442"]
    pw, nn = real["physwave_single_section"], real["nnSVG_single_section"]
    assert (pw["section"], pw["genes"], pw["n_spots"]) == (nn["section"], nn["genes"], nn["n_spots"])
    genes = {r["gene"]:r for r in lu["per_gene_table"]}
    markers = set().union(*lu["domain_assignment"]["markers"].values())
    nonmarker_spatial = [row for name,row in genes.items() if name not in markers and row["q_rand"] < .05]
    nonmarkers = [r for name, r in genes.items() if name not in markers]
    refiltered = dict(zip((r["gene"] for r in nonmarkers), false_discovery_control([r["p_rand"] for r in nonmarkers])))
    with (ROOT / "results/v2_cohort5_paired_gene_tests.tsv").open(encoding="utf-8") as stream:
        lung = {row["gene"]: row for row in csv.DictReader(stream, delimiter="\t")}
    if set(lung) != set(genes):
        raise ValueError("The gene table and lung summary cover different genes")
    omnibus = [r for r in lung.values() if float(r["q_omnibus"]) < .05]
    coarse = [r for r in lung.values() if float(r["q_1400"]) < .05]
    fc = [r for r in lung.values() if float(r["q_250_minus_1400"]) < .05]
    if [r["gene"] for r in fc] != ["POSTN"] or float(fc[0]["t_250_minus_1400"]) >= 0:
        raise ValueError("Reassess the manuscript's fine-minus-coarse interpretation")
    disc = lu["discoveries"]
    domain = disc["r_sota"]["shared_domain_QLF"]
    any_call = disc["physwave_exact_rand_omnibus"]
    results = {
        "PWnOmni": any_call, "PWnUnion": disc["physwave_exact_rand_union"],
        "PWnMeanOutside": disc["physwave_rand_omni_not_in_mean_de"],
        "PWnDomain": f"{domain['n_fdr05']:,}", "PWnOverlap": any_call - disc["physwave_rand_omni_not_in_domain_qlf"],
        "PWdomainPct": f"{100*domain['n_fdr05']/len(genes):.1f}",
        "PWnOmniUp": sum(all(float(r[f"mean_{w}"]) > 0 for w in lu["wavelengths_um"]) for r in omnibus),
        "PWnCoarseUp": sum(float(r["mean_1400"]) > 0 for r in coarse),
        "PWpostnQ": p_tex(float(fc[0]["q_250_minus_1400"])),
        "PWpostnT": f"{float(fc[0]['t_250_minus_1400']):.2f}",
        "PWnNonmarker": f"{len(nonmarkers):,}", "PWnRefiltered": sum(v < .05 for v in refiltered.values()),
        "PWmxRefiltered": p_tex(refiltered["MX1"]),
        "PWnonmarkerOmni": len(nonmarker_spatial),
        "PWnonmarkerOverlap": sum(row["domain_qlf_fdr"] < .05 for row in nonmarker_spatial),
        "PWnDomainLevels": len(domain["patients_per_domain"]), "PWdomainDf": domain["residual_df"],
        "PWMinDomainPairs": int(min(domain["patients_per_domain"].values())),
        "PWMaxDomainPairs": int(max(domain["patients_per_domain"].values())),
        "PWunassigned": f"{lu['domain_assignment']['unassigned_ties_or_no_signal']:,}",
        "PWnJointEB": disc["physwave_eb_joint_unique"],
        "PWnFC": disc["physwave_fine_vs_coarse_rand"],
        "PWwilcox": disc["spot_wilcoxon_first300_tested"],
        "PWluWall": f"{lu['performance']['physwave_wall_seconds']:,.0f}",
        "PWluMem": f"{lu['performance']['peak_rss_gib']:.2f}",
        "PWmxq": p_tex(genes["MX1"]["q_rand"]), "PWmxEdge": p_tex(genes["MX1"]["edger_fdr"]),
        "PWmxDeseq": p_tex(genes["MX1"]["deseq2_fdr"]),
        "PWtimingSpots": f"{pw['n_spots']:,}", "PWtime": f"{pw['wall_seconds']:.2f}",
        "PWnnTime": f"{nn['wall_seconds']:.2f}", "PWnSets": len(paths["paired_self_contained"]),
        "PWnPathBH": sum(r["q"] < .05 for r in paths["paired_self_contained"]),
    }
    by_pathway = {r["pathway"]:r for r in paths["paired_self_contained"]}
    results["PWangq"] = p_tex(by_pathway["HALLMARK_ANGIOGENESIS"]["q"])
    results["PWifnaq"] = p_tex(by_pathway["HALLMARK_INTERFERON_ALPHA_RESPONSE"]["q"])
    for prefix, baseline in [("PWlu", disc["r_sota"]), ("PWad", real),
                             ("PWst", comparisons["stereoseq_stds0000056"]),
                             ("PWtn", comparisons["xenium_gse348499_full44"])]:
        results[prefix+"Edge"] = f"{baseline['edgeR_QLF']['n_fdr05']:,}"
        results[prefix+"Deseq"] = f"{baseline['DESeq2']['n_fdr05']:,}"
    results["PWadDes"] = real["DESpace2_dsp_test"]["n_fdr05"]
    for method, label in [("edgeR_QLF", "Edge"), ("DESeq2", "Deseq"), ("DESpace2_dsp_test", "Des")]:
        results["PWadRho"+label] = f"{real[method]['vs_physwave']['spearman_rho']:.3f}"
    for w, label in zip(lu["wavelengths_um"], ["Fine", "Middle", "Coarse"]):
        results["PWband"+label] = disc["physwave_exact_rand_by_wl"][str(w)]
    for key, label in [(pw,"PW"), (nn,"PWnn")]:
        times = key["repetitions_seconds"]
        results[label+"TimeRange"] = f"{min(times):.2f}--{max(times):.2f}"
    rows = []
    calibration = []
    methods = ("physwave", "despace4", "despace16")
    results["PWnullSixteenAny"] = followup["despace16"]["cohorts_with_any_bh_call"]
    lo, hi = followup["despace16"]["cohort_fraction_wilson95"]
    results["PWnullSixteenCI"] = f"{100*lo:.1f}--{100*hi:.1f}"
    results["PWnullFourAny"] = followup["despace4"]["cohorts_with_any_bh_call"]
    results["PWnullPhysAny"] = followup["physwave"]["cohorts_with_any_bh_call"]
    for sc, label, metric, field in [
        ("strict_null", "Strict null", "nominal", "PWsimNull"),
        ("pure_mean_shift", "Mean shift", "nominal", "PWsimMean"),
        ("pure_composition_shift", "Composition shift", "nominal", "PWsimComp"),
        ("micro_scale_aggregation", "Fine-scale aggregation", "bh", "PWsimFine"),
        ("macro_to_boundary_redistribution", "Boundary redistribution", "bh", "PWsimBoundary"),
        ("domain_interaction_control", "Domain mean interaction", "bh", "PWsimDomain")]:
        row = sim[sc]
        values = [f"{100*row[key][metric]['mean']:.2f}" if key in row else "---"
                  for key in ("physwave", "despace4", "despace16")]
        results[field] = "/".join(v for v in values if v != "---")
        intervals = []
        for method in ("despace4","despace16"):
            if method in row["paired_differences"]:
                entry = row["paired_differences"][method]
                lo, hi = entry["ci95"]
                intervals.append("$" + rf"{100*entry['mean']:+.1f}\;[{100*lo:+.1f},\,{100*hi:+.1f}]$")
            else:
                intervals.append("---")
        rows.append(" & ".join([label, *values, *intervals]) + r" \\")
        if sc == "strict_null":
            fdp = [followup[m]["fraction_with_any_bh_call"] for m in methods]
            nominal = [followup[m]["nominal_gene_call_rate"] for m in methods]
        elif metric == "bh":
            fdp = [row[m]["fdp"]["mean"] for m in methods]
            nominal = []
            for m in methods:
                null_rates = []
                for cohort in matched["cohorts"][sc]:
                    p = np.asarray(cohort["physwave_p"] if m == "physwave" else cohort["despace_p"][m.removeprefix("despace")])
                    untouched = ~np.isin(np.arange(len(p)), cohort["target"])
                    null_rates.append((p[untouched] <= .05).mean())
                nominal.append(np.mean(null_rates))
        else:
            continue
        calibration.append(" & ".join([label, *(f"{100*v:.2f}" for v in (*fdp, *nominal))]) + r" \\")
    results["PWsimRows"] = "\n".join(rows)
    results["PWsimCalibrationRows"] = "\n".join(calibration)
    results["PWpathRows"] = "\n".join(
        f"{pathway_name(r['pathway'])} & {r['background_overlap']} & {r['statistic']:.3f} & "
        rf"$ {p_tex(r['p'])} $ & $ {p_tex(r['q'])} $ \\" for r in paths["paired_self_contained"][:5])
    results["PWrankRows"] = "\n".join(
        f"{pathway_name(r['pathway'])} & {r['background_overlap']} & {r['rank_biserial']:.3f} & "
        rf"$ {p_tex(r['p'])} $ & $ {p_tex(r['q'])} $ \\" for r in paths["ranked"][:5])
    return "% Generated by scripts/render_v2_evidence.py from results/.\n" + "".join(
        "\\newcommand{\\" + name + "}{" + str(val) + "}\n" for name, val in results.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if manuscript fields are stale")
    check = parser.parse_args().check
    expected = fields()
    if check:
        if OUT.read_text(encoding="utf-8") != expected:
            raise SystemExit("Regenerate manuscript/v2_results.tex from the current outputs")
    else:
        OUT.write_text(expected, encoding="utf-8")
