"""Rebuild follow-up contrasts and exact tests from the archived section measurements."""
from itertools import combinations, islice
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from stage_luad_validation import digest


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def read(name):
    return json.loads((RES / name).read_bytes())


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


def read_sections(series):
    result = read(f"v2_luad_validation_{series}.json")
    assert digest(RES / result["manifest"]) == result["manifest_sha256"]
    assert digest(RES / "v2_cohort5_paired_gene_tests.tsv") == result["discovery_panel_sha256"]
    measured = []
    for s in result["sections"]:
        if not s["ineligible_wavelengths"]:
            for gene, energy in s["energy"].items():
                measured.append((s["stage"], s["patient"], gene, *energy))
    by_patient = pd.DataFrame(measured, columns=["stage", "patient", "gene", "250", "600", "1400"])
    return result, by_patient.groupby(["stage", "patient", "gene"]).mean()


def check_paired(series, stage):
    result, frame = read_sections(series)
    data = result["IAC_minus_" + stage]
    diff = (frame.loc["IAC"] - frame.loc[stage]).dropna()
    for g, row in diff.groupby(level="gene"):
        close(row.mean().values, list(data["mean_by_gene"][g].values()))
    postn = diff.xs("POSTN", level="gene")
    z = (postn["1400"] - postn["250"]).to_numpy()
    o = data["postn"]
    close(z, [v["contrast"] for v in o["per_patient"]])
    close([postn["250"].mean(), postn["1400"].mean(), z.mean()],
          [o["stage_difference_250"], o["stage_difference_1400"], o["coarse_minus_fine"]])
    leave = [np.delete(z, k).mean() for k in range(len(z))]
    close([min(leave), max(leave)], o["leave_one_out_range"])
    assert (z > 0).sum() == o["positive"]
    bits = np.arange(len(z))
    hits = 0
    for start in range(0, 2**len(z), 4096):
        ids = np.arange(start, min(start+4096, 2**len(z)))[:, None]
        sums = (1 - 2*((ids >> bits) & 1)) @ z
        hits += np.count_nonzero(abs(sums) >= abs(z.sum()) - 1e-13)
    assert hits/2**len(z) == o["exact_p"]
    rng = np.random.default_rng(20261129)
    close(np.quantile(rng.choice(z, (10000, len(z))).mean(1), [.025, .975]), o["bootstrap95"])
    if series == "discovery":
        rows = result["sections"]
        off = pd.DataFrame([(s["stage"], s["patient"], s["postn_without_targets"][2]-s["postn_without_targets"][0])
                            for s in rows], columns=["stage","patient","d"]).groupby(["stage","patient"]).d.mean()
        close((off["IAC"]-off[stage]).mean(), o["targets_omitted_from_nmf"]["coarse_minus_fine"])
        with np.load(RES / "v2_cohort5_paired_effects.npz") as original:
            for g in result["tested_targets"]:
                values = diff.xs(g, level="gene").loc[list(original["patients"])]
                close(values, original["differences"][:, list(original["genes"]).index(g), :])
        # Exercise the general paired CLI inference on real section measurements.
        # The 13 follow-up targets have a different BH family, so compare raw p here.
        from run_real_cohort import inference
        sections = pd.DataFrame([
            (s["patient"], s["section"], int(s["stage"] == "IAC"), g, w, True, v)
            for s in rows for g, bands in s["energy"].items() for w, v in zip(result["waves_um"], bands)
        ], columns=["patient_id","section_id","group","gene","wavelength","eligible","debiased"])
        opts = SimpleNamespace(paired=True, wavelengths=result["waves_um"], fine_wavelengths=[250],
                               coarse_wavelengths=[1400], draws=1999, seed=0, exact_limit=2**19)
        names = result["tested_targets"]
        computed, _ = inference(sections, "debiased", opts, sorted(postn.index), None, names)
        reference = pd.read_csv(RES / "v2_cohort5_paired_gene_tests.tsv", sep="\t").set_index("gene").loc[names]
        for w in opts.wavelengths:
            close(computed["bands"].query("wavelength == @w").p, reference[f"p_{w}"])
        close(computed["omnibus"].p, reference.p_omnibus)
        close(computed["fine_vs_coarse"].p, reference.p_250_minus_1400)
    print(series, len(z), "paired patients, all bands and exact POSTN test verified")
    return set(postn.index)


def check_japan():
    result, frame = read_sections("takano")
    names = result["tested_targets"]
    for later in ("IAC", "MIA"):
        report = result[later+"_minus_AIS"]
        early = frame.loc["AIS"].unstack("gene")
        late = frame.loc[later].unstack("gene")
        assert set(early.index).isdisjoint(late.index)
        delta = (late.mean() - early.mean()).unstack(0)
        for g in names:
            close(delta.loc[g, ["250", "600", "1400"]], [report["mean_by_gene"][g][w] for w in ("250", "600", "1400")])
        def coarse_fine(tab):
            return (tab["1400", "POSTN"] - tab["250", "POSTN"]).to_numpy()
        a, b = coarse_fine(early), coarse_fine(late)
        close(b.mean()-a.mean(), report["postn"]["coarse_minus_fine"])
        rng = np.random.default_rng(20261129)
        aa, bb = rng.choice(a, (10000, len(a))).mean(1), rng.choice(b, (10000, len(b))).mean(1)
        close(np.quantile(bb-aa, [.025,.975]), report["postn"]["bootstrap95"])
        if later == "IAC":
            assert "exact_p" not in report["postn"] and "omnibus_family" not in report
            continue
        other = sorted(set(names)-{"POSTN"})
        data = pd.concat([early, late])
        columns = [(w, g) for g in other for w in ("250", "600", "1400")]
        v = data.loc[:, columns].to_numpy()
        sd = v.std(0, ddof=1)
        features = np.column_stack((coarse_fine(data), np.divide(v, sd, out=np.zeros_like(v), where=sd>0)))
        # A contrast matrix with two constant weights per row is independent of the production subset sums.
        def scores(weights):
            differences = abs(weights @ features)
            return np.column_stack((differences[:, 0], differences[:, 1:].reshape(-1, len(other), 3).max(axis=2)))
        weights = np.r_[np.repeat(-1/len(a), len(a)), np.repeat(1/len(b), len(b))]
        observed = scores(weights[None])[0]
        choices = combinations(range(len(data)), len(a))
        counts = np.zeros(len(other)+1, dtype=int)
        m = 0
        while block := list(islice(choices, 4096)):
            keys = np.array(block)
            plan = np.full((len(keys), len(data)), 1/len(b))
            np.put_along_axis(plan, keys, -1/len(a), axis=1)
            counts += (scores(plan) >= observed - 1e-12).sum(0)
            m += len(keys)
        p = counts/m
        assert m == report["allocations"] and p[0] == report["postn"]["exact_p"]
        np.testing.assert_array_equal(p[1:], [report["omnibus_family"][g]["p"] for g in other])
        close(multipletests(p[1:], method="fdr_bh")[1], [report["omnibus_family"][g]["q"] for g in other])
    print("Takano patient weights, descriptive contrast and all exact secondary probabilities verified")


def check_disks():
    obj = read("v2_luad_footprint.json")
    assert obj["whole_section_sha256"] == digest(RES / "v2_luad_validation_discovery.json")
    data = read("v2_luad_validation_discovery.json")["IAC_minus_preinvasive"]["postn"]
    frame = pd.DataFrame(data["per_patient"])
    x = np.column_stack((np.ones(len(frame)), frame.log_area_ratio))
    y = frame.contrast.to_numpy()
    gram = np.linalg.inv(x.T @ x)
    coef = gram @ x.T @ y
    leverage = np.einsum("ij,ij->i", x@gram, x)
    scores = x*((y-x@coef)/(1-leverage))[:, None]
    se = np.sqrt(np.diag(gram @ scores.T @ scores @ gram))
    s = obj["summary"]
    close(coef, [s["area_model"]["intercept"], s["area_model"]["slope"]])
    close(coef[0] + np.array([-1,1])*t.ppf(.975,len(y)-2)*se[0], s["area_model"]["intercept95"])
    close(spearmanr(x[:,1], y).statistic, s["area_model"]["spearman"])
    rows = [r for r in obj["sections"] if r["postn"] is not None]
    assert all(r["depth_um"] >= obj["radius_um"] for r in rows) and len(rows) == s["eligible_sections"]
    if s["eligible_pairs"]:
        obs = pd.DataFrame([(r["patient"],r["stage"],r["postn"][2] - r["postn"][0]) for r in rows],
                           columns=["patient","stage","contrast"])
        stages = obs.groupby(["patient","stage"]).contrast.mean().unstack().dropna()
        d = stages.IAC - stages.preinvasive
        close(d.mean(), s["coarse_minus_fine"])
        assert len(d) == s["eligible_pairs"] and (d > 0).sum() == s["positive"]
        close(frame.set_index("patient").loc[stages.index].contrast.mean(), s["whole_section_same_patients"])
    print("Fixed-footprint pairs and area regression with HC3 uncertainty verified")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        assert check_paired("discovery", "preinvasive").isdisjoint(check_paired("disjoint", "MIA"))
        check_japan()
        check_disks()
