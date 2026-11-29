"""Rebuild the matched counts and verify the lung-cohort and runtime source data."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits

from _sim_comparators import NGENES, SCENARIOS, assignments, geometry, patients, randomize, simulate
from _r_runtime import run_r
from run_nugget_debias_ablation import ARM, NUG, score_sections
from run_sim_benchmark import EFFECTS, SEED, assay_fields, streams
from run_v2_normalization_ablation import BACKGROUND

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def verify_simulations(audit_dir):
    data = read("v2_despace2_full_ablation.json")
    assert data["cohorts_per_scenario"] == 100 and len(data["cohorts"]) == 6
    followup = read("v2_despace16_strict_null.json")
    null_rows = {r["replicate"]: r for r in followup["cohorts"]}
    assert len(followup["cohorts"]) == 100 and set(null_rows) == set(range(100))
    assert (followup["r_version"], followup["despace_version"]) == (data["r_version"], data["despace_version"])
    effect_sizes = dict(zip(SCENARIOS, (1.25, 1.25, .5, .5)))
    verified_hashes = set()
    r_fits = 0
    np.savetxt(audit_dir / "sites.csv", geometry()[0].coordinates, delimiter=",", header="x,y", comments="")
    r_check = {}
    for scenario, cohorts in data["cohorts"].items():
        positive_control = scenario == "domain_interaction_control"
        signal = scenario in SCENARIOS[2:] or positive_control
        assert sorted(c["replicate"] for c in cohorts) == list(range(100))
        target = np.arange(NGENES) < (NGENES if scenario == "strict_null" else NGENES // 3)
        measures = {}
        for cohort in cohorts:
            rep = cohort["replicate"]
            if scenario == "strict_null" or positive_control:
                keys = (8 if positive_control else 1, ARM, rep)
            else:
                keys = (2, ARM, SCENARIOS.index(scenario), EFFECTS.index(effect_sizes[scenario]), rep)
            field, nb, poisson, exp_rng, _, labels, _ = streams(*keys)
            rates, mix, _ = simulate(field, ARM, "strict_null" if positive_control else scenario,
                                     effect_sizes.get(scenario, 0))
            if positive_control:
                xy = geometry()[0].coordinates
                mask = np.all(xy >= np.median(xy, axis=0), axis=1)
                delta = np.full(len(xy), -2 * mask.sum() / sum(~mask))
                delta[mask] = 2
                for g in np.flatnonzero(target):
                    rates[:, 2*ARM:, g] += delta[:, None]
            normalized = next(v for assay, v, _ in assay_fields(rates, nb, poisson, exp_rng, False)
                              if assay == "nb_count")
            exposure = 20 * streams(*keys)[3].lognormal(0, .15, rates.shape[:2])
            counts = np.rint(normalized * exposure[:, :, None]).astype("<i4")
            bg_rng = np.random.default_rng(np.random.SeedSequence([SEED, *keys], spawn_key=(7,)))
            exposures = exposure[:, :, None] * np.repeat([r for _, r in BACKGROUND], [n for n, _ in BACKGROUND])
            bg = bg_rng.poisson(bg_rng.gamma(30, exposures / 30)).astype("<i4")
            matrix = np.concatenate((counts, bg), axis=2)
            digest = hashlib.sha256(matrix.transpose(1, 0, 2).tobytes()).hexdigest()
            assert digest == cohort["sha256"] == cohort["r_sha256"] and digest not in verified_hashes
            verified_hashes.add(digest)
            np.testing.assert_array_equal(np.flatnonzero(target), cohort["target"])
            norm = np.log1p(counts * (10000 / matrix.sum(axis=2))[:, :, None])
            boundary = scenario == SCENARIOS[3]
            sections = score_sections(norm, mix, boundary, fixture=True)[0]
            band = sections["biological" if boundary else "energy"][NUG[0]]
            p, _ = randomize(patients(band), assignments(2*ARM, labels))
            np.testing.assert_array_equal(p, cohort["physwave_p"])
            r_p = cohort["despace_p"]
            if scenario == "strict_null":
                new = null_rows[rep]
                assert digest == new["sha256"] == new["r_sha256"]
            if rep == 0:
                # A second route crosses the language boundary in plain text with
                # a different row order and independently constructed R metadata.
                np.savetxt(audit_dir / (scenario + ".tsv"), matrix.reshape(-1,200), fmt="%d", delimiter="\t")
                r_check[scenario] = dict(r_p)
                if scenario == "strict_null":
                    r_check[scenario]["16"] = new["despace16_p"]
            assert set(r_p) == ({"4", "16"} if signal else {"4"})
            r_fits += len(r_p)
            for name, pv in {"physwave": p, **{"despace"+k:v for k,v in r_p.items()}}.items():
                pv = np.asarray(pv)
                assert pv.shape == (NGENES,) and np.all((pv >= 0) & (pv <= 1))
                hit = false_discovery_control(pv) <= .05
                false = hit & ~target if signal else hit
                measures.setdefault(name, []).append([np.mean(pv[target]<=.05), hit[target].mean(),
                                                       false.sum()/max(1, hit.sum())])
        rates_summary = data["summary"][scenario]
        metric_index = 1 if signal else 0
        boot = np.random.default_rng(SEED).integers(0,100,size=(5000,100))
        for method, values in measures.items():
            values = np.asarray(values)
            for k, metric in enumerate(("nominal", "bh", "fdp")):
                report = rates_summary[method][metric]
                np.testing.assert_allclose([report["mean"], report["mc_se"]],
                                           [values[:,k].mean(), values[:,k].std(ddof=1)/10], atol=1e-12)
            if method != "physwave":
                delta = np.array(measures["physwave"])[:,metric_index] - values[:,metric_index]
                paired = rates_summary["paired_differences"][method]
                assert paired["metric"] == ("bh" if signal else "nominal")
                np.testing.assert_allclose(paired["mean"], delta.mean(), atol=1e-12)
                np.testing.assert_allclose(paired["ci95"], np.percentile(delta[boot].mean(axis=1), [2.5,97.5]))
        print(f"{scenario}: checked both input hashes, every PhysWave p-value and all paired summaries", flush=True)
    assert len(verified_hashes) == 600 and r_fits == 900
    strict = sorted(data["cohorts"]["strict_null"], key=lambda row: row["replicate"])
    for name, raw in [("physwave", [r["physwave_p"] for r in strict]),
                      ("despace4", [r["despace_p"]["4"] for r in strict]),
                      ("despace16", [null_rows[i]["despace16_p"] for i in range(100)])]:
        p = np.array(raw)
        assert p.shape == (100, 12) and np.all((p >= 0) & (p <= 1))
        any_call = (false_discovery_control(p, axis=1) <= .05).any(axis=1)
        record = followup["summary"][name]
        assert int(any_call.sum()) == record["cohorts_with_any_bh_call"]
        np.testing.assert_allclose([np.mean(p <= .05), np.mean(any_call)],
                                   [record["nominal_gene_call_rate"], record["fraction_with_any_bh_call"]])
    run_r(ROOT / "scripts/verify_matched_despace.R", audit_dir, single_thread=True)
    audited = json.loads((audit_dir / "audit.json").read_bytes())
    assert set(audited) == set(r_check)
    for scenario, fits in r_check.items():
        assert set(fits) == set(audited[scenario])
        for grid, p in fits.items():
            np.testing.assert_allclose(p, audited[scenario][grid], rtol=1e-7, atol=1e-10)
    print("600 original count matrices and 900 official R fit records verified", flush=True)
    print("100 additional strict-null D16 fit records verified; 9 primary and 1 follow-up independent R refits reproduced", flush=True)
    print("Default and fixed-domain DESpace2 filters returned identical target p-values in each of these 10 fits", flush=True)


def verify_lung():
    lu = read("v2_cohort5_gse307534_summary.json")
    table = lu["per_gene_table"]
    with np.load(RESULTS / "v2_cohort5_paired_effects.npz") as source:
        np.testing.assert_array_equal(source["genes"], [r["gene"] for r in table])
        d = source["differences"]
        waves = source["wavelengths_um"]
    n, g, b = d.shape
    assert (n, g, b) == (20, 2021, 3)
    with (RESULTS / "v2_cohort5_paired_gene_tests.tsv").open(encoding="utf-8") as stream:
        exported = list(csv.DictReader(stream, delimiter="\t"))
    np.testing.assert_array_equal([r["gene"] for r in exported], [r["gene"] for r in table])
    all_bands = np.concatenate((d, d[:, :, :1] - d[:, :, -1:]), axis=2)
    x = all_bands.reshape(n,-1)
    norm2 = (x*x).sum(axis=0)
    def studentized(sums):
        denominator = np.sqrt(np.maximum(n*norm2 - sums*sums, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.abs(sums) * np.sqrt(n-1) / denominator
        return np.where(norm2 > 0, value, 0)
    observed = studentized(x.sum(axis=0)).reshape(g,b+1)
    hits = np.zeros((g,b+1),dtype=int)
    omni = np.zeros(g,dtype=int)
    total = 2**(n-1)
    for start in range(0,total,256):
        mask = np.arange(start,start+256)[:,None]
        signs = np.c_[np.ones(256), 1 - 2*((mask >> np.arange(n-1)) & 1)]
        scores = studentized(signs @ x).reshape(-1,g,b+1)
        hits += (scores >= observed-1e-10).sum(axis=0)
        omni += (scores[:,:,:b].max(axis=2) >= observed[:,:b].max(axis=1)-1e-10).sum(axis=0)
    np.testing.assert_array_equal(omni/total, [r["p_rand"] for r in table])
    q = false_discovery_control(omni/total)
    np.testing.assert_allclose(q, [r["q_rand"] for r in table], atol=1e-12)
    adjusted = false_discovery_control(hits/total,axis=0)
    band = adjusted[:,:b] < .05
    for k, label in enumerate(("250", "600", "1400", "250_minus_1400")):
        means = all_bands[:,:,k].mean(axis=0)
        for prefix, correct in [("mean", means), ("t", observed[:,k]*np.sign(means)),
                                ("p", hits[:,k]/total), ("q", adjusted[:,k])]:
            np.testing.assert_allclose([float(r[f"{prefix}_{label}"]) for r in exported], correct,
                                       rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose([float(r["q_omnibus"]) for r in exported], q)
    np.testing.assert_array_equal([float(r["p_omnibus"]) for r in exported], omni/total)
    disc = lu["discoveries"]
    assert int(band.any(axis=1).sum()) == disc["physwave_exact_rand_union"]
    np.testing.assert_array_equal(band.sum(axis=0),
                                  [disc["physwave_exact_rand_by_wl"][str(int(w))] for w in waves])
    assert int((q < .05).sum()) == disc["physwave_exact_rand_omnibus"]
    joint = (q < .05) & np.array([r["domain_qlf_fdr"] >= .05 for r in table])
    assert joint.sum() == disc["physwave_rand_omni_not_in_domain_qlf"]
    domain = lu["domain_assignment"]
    assert sum(domain["counts_per_patient_stage_domain"].values()) + domain["unassigned_ties_or_no_signal"] == lu["total_spots"]
    stages = defaultdict(dict)
    for key, spots in domain["counts_per_patient_stage_domain"].items():
        patient, stage, compartment = key.split("__")
        stages[patient,compartment][stage] = spots
    pairs = [key for key, counts in stages.items()
             if set(counts) == {"LUAD","Preinvasive"} and min(counts.values()) >= 10]
    support = {k:n for k,n in Counter(k for _,k in pairs).items() if n >= 10}
    fit = disc["r_sota"]["shared_domain_QLF"]
    assert support == fit["patients_per_domain"]
    pairs = sorted((p,c) for p,c in pairs if c in support)
    donors = sorted({p for p,c in pairs})
    nonreference = sorted(support)[1:]
    design = []
    for pair in pairs:
        p,c = pair
        for invasive in (False, True):
            design.append([v == pair for v in pairs] + [invasive and v == p for v in donors]
                          + [invasive and v == c for v in nonreference])
    rank = np.linalg.matrix_rank(design)
    assert rank == len(design[0]) and len(design)-rank == fit["residual_df"]
    path = read("v2_cohort5_gse307534_enrichment.json")
    for k,f in [("summary_sha256","v2_cohort5_gse307534_summary.json"),
                ("paired_effects_sha256","v2_cohort5_paired_effects.npz")]:
        assert path[k] == hashlib.sha256((RESULTS/f).read_bytes()).hexdigest()
    verify_paired_pathways(d, [r["gene"] for r in table], path)
    print("All 2,021 direct paired t omnibus, band and fine-minus-coarse results verified", flush=True)


def verify_paired_pathways(differences, genes, report):
    gmt = (ROOT / "data/reference/h.all.v2024.1.Hs.symbols.gmt").read_bytes()
    assert hashlib.sha256(gmt).hexdigest() == report["gmt_sha256"]
    studied = set(genes)
    covered = {}
    for line in gmt.decode().splitlines():
        name, _, *symbols = line.split("\t")
        members = studied.intersection(symbols)
        if len(members) >= 10:
            covered[name] = members
    rows = report["paired_self_contained"]
    assert len(rows) == len(covered) and {r["pathway"] for r in rows} == covered.keys()
    n = len(differences)
    patterns = 2**(n - 1)
    assert report["paired_patterns"] == patterns
    grams, observed = [], []
    for row in rows:
        members = covered[row["pathway"]]
        assert len(members) == row["background_overlap"]
        expression = differences[:, np.isin(genes, list(members)), :].reshape(n, -1)
        scale = np.sqrt((expression**2).sum(axis=0))
        unit = expression / np.where(scale == 0, 1., scale)
        observed.append(np.mean(unit.sum(axis=0)**2))
        grams.append((unit @ unit.T) / unit.shape[1])
    observed = np.asarray(observed)
    np.testing.assert_allclose(observed, [r["statistic"] for r in rows])
    hits = np.zeros(len(rows), dtype=int)
    for start in range(0, patterns, 4096):
        ids = np.arange(start, min(start+4096, patterns))
        signs = np.column_stack((np.ones(len(ids)), 1 - 2*((ids[:, None] >> np.arange(n-1)) & 1)))
        for i, gram in enumerate(grams):
            scores = np.einsum("ij,ij->i", signs @ gram, signs)
            hits[i] += np.count_nonzero(scores >= observed[i] - 1e-12)
    probabilities = hits / patterns
    np.testing.assert_array_equal(probabilities, [r["p"] for r in rows])
    np.testing.assert_allclose(false_discovery_control(probabilities), [r["q"] for r in rows])
    print(f"All {len(rows)} patient-paired Hallmark statistics, exact p-values and BH values verified", flush=True)


def verify_timing():
    real = read("v2_r_sota_benchmark.json")
    ad = real["ad_gse220442"]
    a,b = ad["physwave_single_section"],ad["nnSVG_single_section"]
    assert a["genes"] == b["genes"] and len(a["genes"]) == 50
    assert a["section"] == b["section"] == "GSE220442_1_1"
    assert a["n_spots"] == b["n_spots"]
    assert a["input_sha256"] == b["input_sha256"] and len(a["input_sha256"]) == 3
    for t in (a,b):
        times = t["repetitions_seconds"]
        assert len(times) == 3 and np.all(np.asarray(times)>0)
        np.testing.assert_allclose(np.median(times),t["wall_seconds"])
    assert real["xenium_gse348499_full44"]["n_samples"] == 44
    print("Identical timing section and 50 genes, median of three measured runs each; 44 TNBC donors", flush=True)


def verify_six_section_tests(x, case, genes, bands, tables):
    """Rebuild the four two-group tests and omnibus for a complete 3-vs-3 design."""
    import pandas as pd
    from scipy import optimize, special, stats

    assert x.shape == (6, len(genes), 3) and case.sum() == 3 and np.isfinite(x).all()
    x = np.concatenate((x, x[:, :, :1]-x[:, :, -1:]), axis=2)

    def score(mask):
        a, b = x[mask], x[~mask]
        diff = a.mean(axis=0)-b.mean(axis=0)
        var = (a.var(axis=0, ddof=1)+b.var(axis=0, ddof=1))/2
        se = np.sqrt(var * 2/3)
        return diff, np.divide(diff, se, out=np.zeros_like(diff), where=se>0), var

    effect, signed, variance = score(case)
    obs = np.abs(signed)
    scores = np.stack([np.abs(score(np.isin(np.arange(6), chosen))[1])
                       for chosen in combinations(range(6), 3)])
    probabilities = (scores >= obs-1e-12).mean(axis=0)
    omnibus_p = (scores[:, :, :3].max(axis=2) >= obs[:, :3].max(axis=1)-1e-12).mean(axis=0)
    for j, wavelength in enumerate([*bands, None]):
        table = pd.DataFrame(tables["fine_vs_coarse"] if wavelength is None else tables["bands"])
        if wavelength is not None:
            table = table.loc[table.wavelength == wavelength]
        table = table.set_index("gene").loc[genes]
        np.testing.assert_allclose(table.effect, effect[:, j], atol=1e-12)
        np.testing.assert_allclose(table.t, signed[:, j], atol=1e-10)
        np.testing.assert_array_equal(table.p, probabilities[:, j])
        np.testing.assert_allclose(table.bh, false_discovery_control(probabilities[:, j]))

        # Fit the variance prior from the pooled within-group variances of this endpoint.
        residual = variance[:, j]
        logged = np.log(np.maximum(residual, np.median(residual[residual>0])*1e-8))
        excess = logged.var(ddof=1) - special.polygamma(1, 2)
        location = logged.mean() + np.log(2) - special.digamma(2)
        if excess <= 1e-12:
            posterior = np.full_like(residual, np.exp(location))
            total_df = 4*len(genes)
        else:
            half = optimize.bisect(lambda k: special.polygamma(1, k)-excess, 1e-8, max(2., 2/excess))
            prior = np.exp(location + special.digamma(half)-np.log(half))
            posterior = (4*residual + 2*half*prior)/(4 + 2*half)
            total_df = min(4 + 2*half, 4*len(genes))
        moderated = effect[:, j] / np.sqrt(posterior * 2/3)
        eb_p = 2*stats.t.sf(np.abs(moderated), total_df)
        np.testing.assert_allclose(table.eb_t, moderated, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(table.eb_p, eb_p, rtol=1e-8)
        np.testing.assert_allclose(table.eb_bh, false_discovery_control(eb_p), rtol=1e-8)
    omnibus = pd.DataFrame(tables["omnibus"]).set_index("gene").loc[genes]
    np.testing.assert_array_equal(omnibus.p, omnibus_p)
    np.testing.assert_allclose(omnibus.bh, false_discovery_control(omnibus_p))


def verify_cortex():
    import pandas as pd
    report = read("ad_gse220442_physwave.json")
    measurements = pd.DataFrame(report["section_endpoints"])
    assert measurements.eligible.all() and len(measurements) == 6*2512*3
    assert all(abs(s["pitch_um"] - 100) < 1. for s in report["sections"])
    labels = measurements.groupby("patient_id").group.first().sort_index()
    assert labels.value_counts().to_dict() == {0: 3, 1: 3}
    genes = sorted(measurements.gene.unique())
    bands = sorted(measurements.wavelength.unique())
    for field, channel in (("debiased", "energy"), ("boundary_debiased", "boundary")):
        x = measurements.pivot(index="patient_id", columns=["gene", "wavelength"], values=field)
        x = x.loc[labels.index, pd.MultiIndex.from_product([genes, bands])].to_numpy().reshape(6, len(genes), 3)
        verify_six_section_tests(x, labels.to_numpy()==1, genes, bands, report["methods"]["nugget_p2"][channel])
    print("All exact and moderated tests verified for six cortex donors, 2,512 genes, energy and boundary", flush=True)


def verify_stereoseq():
    report = read("stereoseq_stds0000056_physwave.json")
    summary = read("stereoseq_stds0000056_summary.json")
    rows = report["section_endpoints"]
    sections = sorted({r["section_id"] for r in rows})
    bands = sorted({r["wavelength_um"] for r in rows})
    genes = rows[0]["genes"]
    assert len(sections) == 6 and len(rows) == 18 and len(genes) == 2000
    assert all(r["genes"] == genes and r["eligible"] for r in rows)
    lookup = {(r["section_id"], r["wavelength_um"]):r for r in rows}
    case = np.array([lookup[s,bands[0]]["group"] == 1 for s in sections])
    assert all(lookup[s,w]["group"] == group for s,group in zip(sections, case) for w in bands)

    def stack(field):
        return np.array([[lookup[s,w][field] for w in bands] for s in sections]).transpose(0,2,1)

    tables = report["primary"]["energy"]
    verify_six_section_tests(stack("debiased"), case, genes, bands, tables)
    comp, total = stack("composition"), stack("total")
    masks = {"all":np.ones(6, dtype=bool), "case":case, "control":~case}
    for row in summary["scale_comp_share"]:
        group = masks[row["group"]]
        j = bands.index(row["wavelength_um"])
        ratio = comp[group,:,j].mean(axis=0) / total[group,:,j].mean(axis=0)
        np.testing.assert_allclose(np.quantile(ratio, [.1,.25,.5,.75,.9]), row["comp_share_q10_q25_median_q75_q90"])
    band_rows = tables["bands"]
    joint = false_discovery_control([r["eb_p"] for r in band_rows]) < .05
    assert joint.sum() == 12 and len({r["gene"] for r,hit in zip(band_rows,joint) if hit}) == 10
    assert [sum(r["eb_bh"]<.05 for r in band_rows if r["wavelength"]==w) for w in bands] == [2,6,4]
    assert len({r["gene"] for r in band_rows if r["eb_bh"]<.05}) == summary["energy"]["eb_any_band_bh05"] == 10
    print("Six axolotl sections: 20 assignments, moderated tests, 2,000 genes, joint BH and composition shares verified", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        with tempfile.TemporaryDirectory(prefix="physwave-audit-") as temp:
            verify_simulations(Path(temp))
        verify_lung()
        verify_cortex()
        verify_stereoseq()
        verify_timing()
