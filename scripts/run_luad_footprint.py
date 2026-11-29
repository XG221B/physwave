"""Check the discovery POSTN contrast at a common tissue footprint."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import statsmodels.api as sm

import physwave as pw
from luad_validation_statistics import BOOTSTRAPS, SEED, WAVES
from run_luad_validation import load_records
from run_v2_cohort5_luad_gse307534 import load_section_raw, make_nmf_basis
from stage_luad_validation import atomic_json, digest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RADIUS_UM = 1500.


def interior_disk(mesh, radius):
    """Use the most interior measured site of a six-neighbour Visium lattice."""
    degree = np.diff(mesh.W.indptr)
    edge = mesh.coordinates[degree < 6]
    distances = cKDTree(edge).query(mesh.coordinates)[0]
    center = int(distances.argmax())
    depth = float(distances[center])
    delta = mesh.coordinates - mesh.coordinates[center]
    ids = np.flatnonzero(np.sum(delta**2, axis=1) <= radius**2) if depth >= radius else np.array([], int)
    return center, depth, ids


def measure(record, panel):
    raw = load_section_raw({"gsm": record["section"]})
    mesh = raw["mesh"]
    center, depth, ids = interior_disk(mesh, RADIUS_UM)
    out = dict(record, center_um=mesh.coordinates[center].tolist(), depth_um=depth, cropped_spots=len(ids))
    if not len(ids):
        return dict(out, reason="insufficient interior radius", crop_area_mm2=None, postn=None)
    edges = sparse.triu(mesh.W[ids][:, ids], k=1, format="coo")
    crop = pw.finite_volume_mesh(mesh.coordinates[ids], mesh.areas[ids],
                                 np.column_stack((edges.row, edges.col)), edges.data, pitch=mesh.pitch, unit=mesh.unit)
    ix = pd.Index(raw["genes"]).get_indexer(panel)
    if np.any(ix < 0):
        raise ValueError("Missing discovery feature")
    counts = raw["X"][:, ix].toarray().astype(float)
    logged = np.log1p(counts * (10000. / raw["lib"][:, None]))
    basis = make_nmf_basis(logged)[ids]
    target = panel.index("POSTN")
    obs = pd.DataFrame(dict(patient_id=record["patient"], section_id=record["section"], exposure=1.),
                       index=pd.Index(ids.astype(str)))
    data = ad.AnnData(X=logged[ids, target, None], obs=obs, var=pd.DataFrame(index=["POSTN"]),
                      obsm={"spatial": crop.coordinates, "composition": basis}, uns={"spatial_unit": "um"})
    table = pw.analyze_section(data, WAVES, mesh=crop, counts=False, reference="none", nugget_power=2,
                               trace_options={"mode": "auto", "probes": 96, "seed": 20261127})
    table = table.set_index("wavelength").reindex(WAVES)
    measured = table.eligible.all() and np.isfinite(table["debiased"]).all()
    return dict(out, crop_area_mm2=float(crop.area / 1e6),
                postn=table.debiased.tolist() if measured else None,
                reason=None if measured else "ineligible band")


def summarize(rows, original):
    full = pd.DataFrame(original["IAC_minus_preinvasive"]["postn"]["per_patient"]).set_index("patient")
    x, y = full.log_area_ratio.to_numpy(), full.contrast.to_numpy()
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3", use_t=True)
    model = {"n": len(y), "area_log_ratio_range": [float(x.min()), float(x.max())],
             "later_area_smaller": int((x < 0).sum()), "later_area_larger": int((x > 0).sum()),
             "intercept": float(fit.params[0]), "intercept95": fit.conf_int()[0].tolist(),
             "slope": float(fit.params[1]), "slope95": fit.conf_int()[1].tolist(),
             "spearman": float(stats.spearmanr(x, y).statistic)}
    valid = [{**row, "fine": row["postn"][0], "coarse": row["postn"][2]} for row in rows if row["postn"] is not None]
    out = {"area_model": model, "eligible_sections": len(valid), "eligible_pairs": 0,
           "excluded_patients": list(full.index), "per_patient": []}
    if not valid:
        return out
    frame = pd.DataFrame(valid)
    means = frame.groupby(["patient", "stage"])[["fine", "coarse", "crop_area_mm2"]].mean()
    both = means.unstack("stage").reindex(columns=pd.MultiIndex.from_product(
        [means.columns, ["IAC", "preinvasive"]])).dropna()
    out["eligible_pairs"] = len(both)
    out["excluded_patients"] = sorted(set(full.index) - set(both.index))
    out["section_area_range_mm2"] = [float(frame.crop_area_mm2.min()), float(frame.crop_area_mm2.max())]
    if both.empty:
        return out
    fine = both["fine", "IAC"] - both["fine", "preinvasive"]
    coarse = both["coarse", "IAC"] - both["coarse", "preinvasive"]
    delta = (coarse - fine).to_numpy()
    whole = full.loc[both.index, "contrast"].to_numpy()
    crop_change = delta - whole
    out.update(coarse_minus_fine=float(delta.mean()), fine=float(fine.mean()), coarse=float(coarse.mean()),
               positive=int((delta > 0).sum()), whole_section_same_patients=float(whole.mean()),
               disk_minus_whole=float(crop_change.mean()),
               per_patient=[dict(patient=p, fine=float(fine[p]), coarse=float(coarse[p]), contrast=float(d))
                            for p, d in zip(both.index, delta)])
    if len(both) >= 2:
        idx = np.random.default_rng(SEED).integers(len(both), size=(BOOTSTRAPS, len(both)))
        out["bootstrap95"] = np.quantile(delta[idx].mean(1), [.025, .975]).tolist()
        out["disk_minus_whole_bootstrap95"] = np.quantile(crop_change[idx].mean(1), [.025, .975]).tolist()
    return out


def main():
    manifest = RESULTS / "v2_cohort5_gse307534_manifest.json"
    source = RESULTS / "v2_luad_validation_discovery.json"
    panel = sorted(pd.read_csv(RESULTS / "v2_cohort5_paired_gene_tests.tsv", sep="\t").gene)
    rows = []
    with threadpool_limits(limits=1):
        for record in load_records("discovery", manifest):
            rows.append(measure(record, panel))
            print(f"{len(rows)}/45 {record['section']}, central disk {rows[-1]['cropped_spots']} spots", flush=True)
    atomic_json(RESULTS / "v2_luad_footprint.json",
                dict(radius_um=RADIUS_UM, manifest_sha256=digest(manifest), whole_section_sha256=digest(source),
                     sections=rows, summary=summarize(rows, json.loads(source.read_bytes()))))


if __name__ == "__main__":
    main()
