"""Rebuild follow-up contrasts and exact tests from the archived section measurements."""
from itertools import combinations, islice
import json
from pathlib import Path, PureWindowsPath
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
    from run_luad_validation import FOLLOWUP_GENES, gene_panel_digest
    assert result["tested_targets"] == list(FOLLOWUP_GENES)
    genes = pd.read_csv(RES / "v2_cohort5_paired_gene_tests.tsv", sep="\t").gene
    assert gene_panel_digest(genes) == result["discovery_gene_list_sha256"]
    measured = []
    for s in result["sections"]:
        if not s["ineligible_wavelengths"]:
            for gene, energy in s["energy"].items():
                measured.append((s["stage"], s["patient"], gene, *energy))
    by_patient = pd.DataFrame(measured, columns=["stage", "patient", "gene", "250", "600", "1400"])
    return result, by_patient.groupby(["stage", "patient", "gene"]).mean()


def check_calibration():
    """Independently align shifted array indices to verify every calibrated ruler."""
    import anndata as ad
    from verify_and_stage_cohorts import read_positions

    def check(frame, xcol, ycol, record):
        grid = frame.set_index(["array_row", "array_col"])[[xcol, ycol]]
        assert grid.index.is_unique
        row, col = (grid.index.get_level_values(i) for i in (0, 1))
        lengths = []
        for dr, dc in ((0, 2), (1, 1), (1, -1)):
            neighbour = grid.reindex(pd.MultiIndex.from_arrays([row+dr, col+dc]))
            delta = neighbour.to_numpy() - grid.to_numpy()
            lengths.extend(np.linalg.norm(delta[np.isfinite(delta).all(axis=1)], axis=1))
        assert len(lengths) == record["neighbor_edges"]
        assert record["spot_footprint_um"] == 55 and record["nominal_pitch_um"] == 100
        close(np.median(lengths), record["median_neighbor_pixels"])
        close(np.median(lengths)*record["microns_per_pixel"], 100.)

    lung_calibrations = read("v2_cohort5_gse307534_summary.json")["section_calibration"]
    for series, folder in (("discovery", "GSE307534"), ("disjoint", "GSE307534_MIA"), ("takano", "Takano2024")):
        follow = read("v2_luad_validation_"+series+".json")
        for item in follow["sections"]:
            raw = ROOT / "data/processed" / folder / item["section"]
            path = next(p for p in (raw/"positions.csv", raw/"tissue_positions.csv",
                                    raw/"tissue_positions_list.csv") if p.is_file())
            names = ["barcode", "tissue", "array_row", "array_col", "y", "x"]
            with path.open(encoding="utf-8-sig") as fh:
                header = 0 if "in_tissue" in fh.readline() else None
            frame = pd.read_csv(path, names=names, header=header)
            check(frame, "x", "y", item["calibration"])
            close(item["pitch_um"], 100.)
            if series == "discovery":
                assert item["calibration"] == lung_calibrations[item["section"]]
    stage = read("dataset_manifest.json")["staging"]
    for section in stage["sections"]:
        raw = ROOT / "data/raw/GSE220442" / Path(*PureWindowsPath(section["source_matrix"]).parts)
        positions, _ = read_positions(raw.parent)
        record = section["spatial_calibration"]
        check(positions, "pxl_col_in_fullres", "pxl_row_in_fullres", record)
        with_path = ROOT / "data/processed/GSE220442" / (section["section_id"]+".h5ad")
        data = ad.read_h5ad(with_path, backed="r")
        try:
            registered = positions.loc[data.obs_names, ["pxl_col_in_fullres", "pxl_row_in_fullres"]]
            close(registered.to_numpy()*record["microns_per_pixel"], data.obsm["spatial"])
        finally:
            data.file.close()
    print("Registered array pitch verified from raw positions for all 89 lung and six cortex sections")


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
        indices = np.random.default_rng(20261129).integers(len(d), size=(10000, len(d)))
        close(np.quantile(d.to_numpy()[indices].mean(axis=1), [.025, .975]), s["bootstrap95"])
        whole = frame.set_index("patient").loc[stages.index].contrast
        close(whole.mean(), s["whole_section_same_patients"])
        close((d - whole).mean(), s["disk_minus_whole"])
        change_draws = d.to_numpy()[indices].mean(axis=1) - whole.to_numpy()[indices].mean(axis=1)
        close(np.quantile(change_draws, [.025, .975]), s["disk_minus_whole_bootstrap95"])
    print("Fixed-footprint pairs and area regression with HC3 uncertainty verified")


def check_zhu():
    result = read("exploratory_postn_gse189487.json")
    assert result["discovery_gene_list_sha256"] == read("v2_luad_validation_discovery.json")["discovery_gene_list_sha256"]
    frame = pd.DataFrame(result["patients"])
    assert frame.patient.is_unique and set(frame.stage.value_counts()) == {2} and len(frame) == 4
    close(frame.energy_1400 - frame.energy_250, frame.coarse_minus_fine)
    fields = ["energy_250", "energy_1400", "coarse_minus_fine"]
    means = frame.groupby("stage")[fields].mean()
    delta = means.loc["IAC"] - means.loc["AIS"]
    close(delta, [result["iac_minus_ais"][k] for k in fields])
    v = frame.coarse_minus_fine.to_numpy()
    outcomes = [v[list(pair)].mean()-np.delete(v, pair).mean() for pair in combinations(range(4), 2)]
    close(np.mean(np.abs(outcomes) >= abs(delta.coarse_minus_fine)-1e-14), result["two_sided_permutation_p"])
    print("Zhu donor-stage contrast and all six independent label allocations verified")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check_calibration()
        assert check_paired("discovery", "preinvasive").isdisjoint(check_paired("disjoint", "MIA"))
        check_japan()
        check_disks()
        check_zhu()
