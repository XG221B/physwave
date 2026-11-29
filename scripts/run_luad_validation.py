"""Measure frozen lung endpoints and summarize patient-level comparisons."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_v2_cohort5_luad_gse307534 import load_section_raw, make_nmf_basis
from luad_validation_statistics import BOOTSTRAPS, SEED, WAVES, paired, patient_stages, unpaired
from stage_luad_validation import atomic_json, digest
import physwave as pw


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# Selected using the pre-correction discovery analysis (07c70c3), before external outcomes.
FOLLOWUP_GENES = ("POSTN", "ATF3", "CEACAM5", "CLDN4", "HTRA1", "IGFBP5", "MARCKSL1",
                  "MDK", "MKI67", "MX1", "PLTP", "SPP1", "TOP2A")


def gene_panel_digest(genes):
    return hashlib.sha256(("\n".join(sorted(genes)) + "\n").encode("utf-8")).hexdigest()


CONFIG = {
    "discovery": ("GSE307534", "v2_cohort5_gse307534_manifest.json"),
    "disjoint": ("GSE307534_MIA", "v2_luad_disjoint_manifest.json"),
    "takano": ("Takano2024", "v2_luad_takano_manifest.json"),
}


def load_records(cohort, manifest):
    records = json.loads(manifest.read_bytes())["sections"]
    if cohort != "discovery":
        return records
    # Peng et al. Supplementary Table S1, Tab 1. Patient IDs use the GEO mapping.
    sites = {i: "Kobe" if i <= 3 else "MD Anderson" if i >= 24 else "Juntendo" for i in range(1, 26)}
    return [dict(section=r["gsm"], patient=r["patient_id"], lesion=r["stage"],
                 stage="IAC" if r["stage"] == "LUAD" else "preinvasive",
                 centre=sites[int(r["patient_id"][1:])]) for r in records]


def shared_panel(root, records, discovery_genes):
    common = set(discovery_genes)
    for row in records:
        with gzip.open(root / row["section"] / "features.tsv.gz", "rt", encoding="utf-8") as stream:
            features = pd.read_csv(stream, sep="\t", header=None, keep_default_na=False)
        common.intersection_update(features.loc[features[2].eq("Gene Expression"), 1])
    return sorted(common)


def measure(task):
    root, record, panel, names, original = task
    with threadpool_limits(limits=1):
        directory = root / record["section"]
        if not original:
            for name, source in record["inputs"].items():
                if digest(directory / name) != source["sha256"]:
                    raise ValueError(f"Corrupt data in {directory / name}")
        file_names = {} if original else {"positions_name": "positions.csv"}
        item = load_section_raw({"gsm": record["section"]}, directory=directory, **file_names)
        ix = pd.Index(item["genes"]).get_indexer(panel)
        if (ix < 0).any():
            raise ValueError("A member of the shared panel is missing")
        matrix = item["X"][:, ix].toarray().astype(np.float64)
        logged = np.log1p(matrix * (10000.0 / item["lib"][:, None]))
        cols = [panel.index(g) for g in names]
        obs = pd.DataFrame(index=pd.Index(np.arange(len(logged)).astype(str)))
        obs["patient_id"], obs["section_id"], obs["exposure"] = record["patient"], record["section"], 1.0
        data = ad.AnnData(X=matrix[:, cols], obs=obs, var=pd.DataFrame(index=names),
                          obsm={"spatial": item["xy_um"]}, layers={"log1p_cp10k": logged[:, cols]},
                          uns={"spatial_unit": "um"})

        def bands(adata, fit):
            adata.obsm["composition"] = make_nmf_basis(fit, rank=6, seed=20261127)
            return pw.analyze_section(adata, WAVES, mesh=item["mesh"], layer="log1p_cp10k",
                                      counts=False, reference="none", nugget_power=2, block_size=128,
                                      trace_options={"mode": "auto", "probes": 96, "seed": 20261127})

        table = bands(data, logged)
        if "debiased" not in table:
            table["debiased"] = np.nan
        table.loc[~table["eligible"], "debiased"] = np.nan
        energy = table.pivot(index="gene", columns="wavelength", values="debiased").loc[names, list(WAVES)]
        bad = [w for w in WAVES if not np.isfinite(energy[w]).all()]
        row = {k: record[k] for k in ("section", "patient", "stage", "centre")}
        if original:
            row["lesion"] = record["lesion"]
        row.update(spots=len(logged), pitch_um=item["pitch_um"], calibration=item["calibration"], area_mm2=item["mesh"].area / 1e6,
                   ineligible_wavelengths=bad, energy={g: [float(v) if np.isfinite(v) else None for v in energy.loc[g]]
                                                        for g in names})
        if original:
            off = bands(data[:, ["POSTN"]].copy(), logged[:, ~np.isin(panel, names)])
            vals = off.set_index("wavelength").reindex(index=WAVES, columns=["debiased"])["debiased"]
            row["postn_without_targets"] = [float(v) if np.isfinite(v) else None for v in vals]
        return row


def main(cohort, workers):
    folder, manifest_name = CONFIG[cohort]
    raw = ROOT / "data/processed" / folder
    manifest = RESULTS / manifest_name
    records = load_records(cohort, manifest)
    table_path = RESULTS / "v2_cohort5_paired_gene_tests.tsv"
    tests = pd.read_csv(table_path, sep="\t").set_index("gene")
    names = list(FOLLOWUP_GENES)
    panel = shared_panel(raw, records, tests.index)
    if not set(names).issubset(panel):
        raise ValueError("The external panel lacks an intended target")
    jobs = [(raw, r, panel, names, cohort == "discovery") for r in records]
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        rows = []
        for row in (pool.map(measure, jobs) if pool is not None else map(measure, jobs)):
            rows.append(row)
            print(f"{cohort} {len(rows)}/{len(records)} {row['section']} ({row['spots']} spots)", flush=True)
    donors = patient_stages(rows, names)
    out = {"series": cohort, "manifest": manifest.name,
           "manifest_sha256": digest(manifest), "discovery_gene_list_sha256": gene_panel_digest(tests.index),
           "target_selection": "Fixed using discovery commit 07c70c3 before external results or calibration correction",
           "waves_um": WAVES, "tested_targets": names, "nmf_panel_size": len(panel),
           "nmf_missing": sorted(set(tests.index) - set(panel)), "sections": rows,
           "bootstrap": {"draws": BOOTSTRAPS, "seed": SEED, "interval": "percentile 95%, patient-level"},
           "ineligible_sections": [r["section"] for r in rows if r["ineligible_wavelengths"]]}
    if cohort == "takano":
        out["IAC_minus_AIS"] = unpaired(donors, names, "AIS", "IAC", same_centre=False)
        out["MIA_minus_AIS"] = unpaired(donors, names, "AIS", "MIA", same_centre=True)
    else:
        before = "preinvasive" if cohort == "discovery" else "MIA"
        summary, ids, _ = paired(donors, names, before, "IAC")
        key = f"IAC_minus_{before}"
        out[key] = summary
        original = load_records("discovery", RESULTS / CONFIG["discovery"][1])
        discovery_patients = {r["patient"] for r in original}
        if cohort == "discovery" and set(ids) != discovery_patients:
            raise ValueError("Discovery donors differ from the original patient roster")
        if cohort == "disjoint" and set(ids) & discovery_patients:
            raise ValueError("MIA/IAC validation donors overlap the discovery cohort")
    atomic_json(RESULTS / f"v2_luad_validation_{cohort}.json", out)
    print(f"Saved {cohort} results", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=tuple(CONFIG) + ("all",), default="all")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for series in CONFIG if args.cohort == "all" else [args.cohort]:
        main(series, args.workers)
