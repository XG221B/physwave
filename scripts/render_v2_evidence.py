"""Render the revision's numerical LaTeX fields and tables from the measured outputs."""
import argparse
import csv
import hashlib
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


def lung_followup_fields():
    discovery = read("v2_luad_validation_discovery")["IAC_minus_preinvasive"]["postn"]
    held = read("v2_luad_validation_disjoint")["IAC_minus_MIA"]["postn"]
    zhu = read("exploratory_postn_gse189487")
    takano = read("v2_luad_validation_takano")
    crop_record = read("v2_luad_footprint")
    whole_path = ROOT / "results/v2_luad_validation_discovery.json"
    if hashlib.sha256(whole_path.read_bytes()).hexdigest() != crop_record["whole_section_sha256"]:
        raise ValueError("Fixed-footprint results refer to a different whole-section analysis")
    disk = crop_record["summary"]
    late, early = takano["IAC_minus_AIS"], takano["MIA_minus_AIS"]
    area = disk["area_model"]

    def ci(interval, factor=1., places=5):
        lo, hi = interval
        return f"[{factor*lo:+.{places}f},\\,{factor*hi:+.{places}f}]"

    fields = {
        "PWdiscPos": discovery["positive"], "PWdiscCI": ci(discovery["bootstrap95"]),
        "PWdiscEffect": f"{discovery['coarse_minus_fine']:+.5f}",
        "PWlooRange": ci(discovery["leave_one_out_range"]),
        "PWoffTargets": f"{discovery['targets_omitted_from_nmf']['coarse_minus_fine']:+.5f}",
        "PWareaRho": f"{area['spearman']:.2f}", "PWareaIntercept": f"{area['intercept']:+.5f}",
        "PWareaCI": ci(area["intercept95"]), "PWdiskN": disk["eligible_pairs"],
        "PWdiskPos": disk["positive"], "PWdiskDelta": f"{disk['coarse_minus_fine']:+.5f}",
        "PWdiskCI": ci(disk["bootstrap95"]), "PWdiskChange": f"{disk['disk_minus_whole']:+.5f}",
        "PWdiskChangeCI": ci(disk["disk_minus_whole_bootstrap95"]), "PWheldPos": held["positive"],
        "PWdiskChangeMilli": f"{1000*disk['disk_minus_whole']:+.2f}",
        "PWdiskChangeMilliCI": ci(disk["disk_minus_whole_bootstrap95"], 1000, 2),
        "PWoffTargetsMilli": f"{1000*discovery['targets_omitted_from_nmf']['coarse_minus_fine']:+.2f}",
        "PWheldDelta": f"{held['coarse_minus_fine']:+.5f}", "PWheldP": f"{held['exact_p']:.3f}",
        "PWjpnDelta": f"{late['postn']['coarse_minus_fine']:+.5f}",
        "PWjpnCI": ci(late["postn"]["bootstrap95"]), "PWithinDelta": f"{early['postn']['coarse_minus_fine']:+.5f}",
        "PWithinP": f"{early['postn']['exact_p']:.3f}",
        "PWjpnPanel": f"{takano['nmf_panel_size']:,}",
        "PWjpnAlloc": f"{early['allocations']:,}",
        "PWjpnHits": sum(r["q"] < .05 for r in early["omnibus_family"].values()),
    }
    zu = zhu["iac_minus_ais"]
    zhu_row = dict(stage_difference_250=zu["energy_250"], stage_difference_1400=zu["energy_1400"],
                   coarse_minus_fine=zu["coarse_minus_fine"], exact_p=zhu["two_sided_permutation_p"])
    crop = dict(stage_difference_250=disk["fine"], stage_difference_1400=disk["coarse"],
                coarse_minus_fine=disk["coarse_minus_fine"], bootstrap95=disk["bootstrap95"])
    def patients(group, after, before):
        return f"{group['n'][after]} / {group['n'][before]}"
    rows = []
    for label, n, report in [
        ("Peng, IAC vs AAH/AIS", f"{discovery['n']} pairs", discovery),
        ("Peng, 3-mm disks", f"{disk['eligible_pairs']} pairs", crop),
        ("Peng, IAC vs MIA", f"{held['n']} pairs", held),
        ("Zhu, IAC vs AIS", "2 / 2", zhu_row),
        ("Takano, IAC vs AIS", patients(late, "IAC", "AIS"), late["postn"]),
        ("Takano, MIA vs AIS", patients(early, "MIA", "AIS"), early["postn"])]:
        vals = [f"${1000*report[k]:+.2f}$" for k in ("stage_difference_250", "stage_difference_1400", "coarse_minus_fine")]
        interval = "$" + ci(report["bootstrap95"], 1000, 2) + "$" if "bootstrap95" in report else "---"
        p = "$" + p_tex(report["exact_p"]) + "$" if "exact_p" in report else "---"
        rows.append(" & ".join([label, n, *vals, interval, p]) + r" \\")
    fields["PWfollowRows"] = "\n".join(rows)
    rows = []
    for g, pq in sorted(early["omnibus_family"].items(), key=lambda item: (item[1]["p"], item[0])):
        vals = [f"${1000*result['mean_by_gene'][g][w]:+.2f}$"
                for result in (late, early) for w in ("250", "600", "1400")]
        rows.append(" & ".join([rf"\textit{{{g}}}", *vals, "$"+p_tex(pq["p"])+"$", "$"+p_tex(pq["q"])+"$"]) + r" \\")
    fields["PWfollowGeneRows"] = "\n".join(rows)
    return fields


def cortex_fields():
    summary = read("ad_gse220442_summary")
    cross = read("ad_gse220442_crosscheck")
    pathway = summary["pathways"]["results"]
    coarse = [100*r["comp_share"] for r in pathway if r["wavelength_um"] == 1400]
    fine = [100*r["comp_share"] for r in pathway if r["wavelength_um"] == 250]
    calibration = read("dataset_manifest")["staging"]["sections"]
    factors = [r["spatial_calibration"]["microns_per_pixel"] for r in calibration]
    marker = next(r for r in cross["canonical_ad_genes"] if r["gene"] == "HSP90AA1")
    q = summary["genes"]["minimum_band_eb_bh"]
    return {
        "PWadLowerEnergyQ": f"{q['energy']:.3f}", "PWadLowerBoundaryQ": f"{q['boundary']:.3f}",
        "PWadRhoPB": f"{cross['spearman_pw_vs_pb_rho']:.3f}", "PWadRhoP": f"{cross['spearman_pw_vs_pb_p']:.3f}",
        "PWadExploratory": cross["quadrants_p005"]["physwave_only_mean_invariant"],
        "PWadBoth": cross["quadrants_p005"]["both"], "PWadMeanOnly": cross["quadrants_p005"]["pseudobulk_only"],
        "PWadFineShare": f"{min(fine):.2f}--{max(fine):.2f}", "PWadCoarseShare": f"{min(coarse):.2f}--{max(coarse):.2f}",
        "PWadCoarseMedian": f"{np.median(coarse):.2f}",
        "PWadFactor": f"{min(factors):.3f}--{max(factors):.3f}",
        "PWadHspT": f"{marker['fvc_eb_t']:+.2f}", "PWadHspP": p_tex(marker["fvc_eb_p"]),
        "PWadHspPB": p_tex(marker["pb_p"]),
    }


def stereoseq_fields():
    summary = read("stereoseq_stds0000056_summary")
    full = read("stereoseq_stds0000056_physwave")
    if not all("0.5 um" in s["coordinate_calibration"] for s in full["sections"]):
        raise ValueError("Recalculate the Stereo-seq cohort with its chip-specific DNB pitch")
    tests = full["primary"]["energy"]
    rows = tests["bands"]
    joint = false_discovery_control([r["eb_p"] for r in rows]) < .05
    post = "PIDD1 | AMEX60DD004419"
    pidd_band = next(r for r in rows if r["gene"] == post and r["wavelength"] == 150)
    pidd_fc = next(r for r in tests["fine_vs_coarse"] if r["gene"] == post)
    shares = {r["wavelength_um"]: 100*r["comp_share_q10_q25_median_q75_q90"][2]
              for r in summary["scale_comp_share"] if r["group"] == "all"}
    return dict(PWstFine=f"{shares[150]:.2f}", PWstMid=f"{shares[400]:.2f}",
                PWstCoarse=f"{shares[1000]:.2f}", PWstBandUnion=summary["energy"]["eb_any_band_bh05"],
                PWstBandJoint=len({r["gene"] for r, hit in zip(rows, joint) if hit}), PWstJointPairs=int(joint.sum()),
                PWstPiddBand=p_tex(pidd_band["eb_bh"]), PWstPiddScale=p_tex(pidd_fc["eb_bh"]),
                PWstPiddFine=f"{pidd_band['effect']:+.2f}",
                PWminSingleCellMemory=f"{min(read(p)['performance']['peak_rss_gib'] for p in ('v2_xenium_full44_summary', 'cosmx_gse346380_summary', 'stereoseq_stds0000056_summary')):.3f}")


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
    if lu["median_pitch_um"] != 100 or len(lu.get("section_calibration", {})) != lu["n_sections"]:
        raise ValueError("Recalculate the lung study using the registered Visium lattice pitch")
    markers = set().union(*lu["domain_assignment"]["markers"].values())
    nonmarker_spatial = [row for name,row in genes.items() if name not in markers and row["q_rand"] < .05]
    nonmarkers = [r for name, r in genes.items() if name not in markers]
    refiltered = dict(zip((r["gene"] for r in nonmarkers), false_discovery_control([r["p_rand"] for r in nonmarkers])))
    with (ROOT / "results/v2_cohort5_paired_gene_tests.tsv").open(encoding="utf-8") as stream:
        lung = {row["gene"]: row for row in csv.DictReader(stream, delimiter="\t")}
    if set(lung) != set(genes):
        raise ValueError("The gene table and lung summary cover different genes")
    omnibus = [r for r in lung.values() if float(r["q_omnibus"]) < .05]
    original_genes = set(read("v2_luad_validation_takano")["tested_targets"]) - {"POSTN"}
    rediscovered = original_genes & {r["gene"] for r in omnibus}
    coarse = [r for r in lung.values() if float(r["q_1400"]) < .05]
    fc = [r for r in lung.values() if float(r["q_250_minus_1400"]) < .05]
    postn = lung["POSTN"]
    disc = lu["discoveries"]
    if len(fc) != disc["physwave_fine_vs_coarse_rand"]:
        raise ValueError("Fine-minus-coarse discovery counts disagree")
    domain = disc["r_sota"]["shared_domain_QLF"]
    any_call = disc["physwave_exact_rand_omnibus"]
    results = {
        "PWnOmni": any_call, "PWnUnion": disc["physwave_exact_rand_union"],
        "PWnRetained": len(rediscovered), "PWitgbq": p_tex(float(lung["ITGB5"]["q_omnibus"])),
        "PWnMeanOutside": disc["physwave_rand_omni_not_in_mean_de"],
        "PWnDomain": f"{domain['n_fdr05']:,}", "PWnOverlap": any_call - disc["physwave_rand_omni_not_in_domain_qlf"],
        "PWdomainPct": f"{100*domain['n_fdr05']/len(genes):.1f}",
        "PWnOmniUp": sum(all(float(r[f"mean_{w}"]) > 0 for w in lu["wavelengths_um"]) for r in omnibus),
        "PWnCoarseUp": sum(float(r["mean_1400"]) > 0 for r in coarse),
        "PWpostnQ": p_tex(float(postn["q_250_minus_1400"])),
        "PWpostnT": f"{float(postn['t_250_minus_1400']):.2f}",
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
        results["PWluShare"+label] = f"{lu['scale_median_comp_share_pct'][str(w)]:.2f}"
        results["PWluRho"+label] = f"{lu['nmf_vs_marker_spearman_rho'][str(w)]:.3f}"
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
    results.update(cortex_fields())
    results.update(stereoseq_fields())
    results.update(lung_followup_fields())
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
