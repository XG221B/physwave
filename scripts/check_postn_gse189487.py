"""Check the POSTN scale contrast in the four independent AIS or IAC donors in GSE189487.

The other two spatial donors have minimally invasive disease. Stages are unpaired.
Run from this checkout with python scripts/check_postn_gse189487.py.
"""
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

from run_real_cohort import coordinates
from run_v2_cohort5_luad_gse307534 import make_nmf_basis, read_10x_mtx
import physwave as pw


ROOT = Path(__file__).resolve().parents[1]
FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
FILE_LIST = f"{FTP}/series/GSE189nnn/GSE189487/suppl/filelist.txt"
SAMPLES = {
    "GSM5702473": ("TD1", "IAC"),
    "GSM5702474": ("TD2", "IAC"),
    "GSM5702476": ("TD5", "AIS"),
    "GSM5702478": ("TD8", "AIS"),
}
INPUTS = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz", "tissue_positions_list.csv.gz")
POSITION_COLUMNS = ("barcode", "in_tissue", "array_row", "array_col", "pixel_row", "pixel_col")


def download_section(directory, sizes, accession):
    directory.mkdir()
    donor, _ = SAMPLES[accession]
    records = {}
    for name in INPUTS:
        filename = f"{accession}_{donor}_{name}"
        url = f"{FTP}/samples/GSM5702nnn/{accession}/suppl/{filename}"
        digest = hashlib.sha256()
        path = directory / name
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            with path.open("wb") as out:
                for block in response.iter_content(1 << 20):
                    out.write(block)
                    digest.update(block)
        if path.stat().st_size != sizes[filename]:
            raise ValueError(f"Size differs from the GEO file list for {filename}")
        records[name] = {"url": url, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    return records


def analyze_donor(directory, accession, panel):
    donor, stage = SAMPLES[accession]
    counts, barcodes, genes = read_10x_mtx(directory)
    positions = pd.read_csv(directory / INPUTS[-1], names=POSITION_COLUMNS).set_index("barcode")
    if not positions.index.is_unique or not pd.Index(barcodes).is_unique:
        raise ValueError(f"Duplicate barcodes in {accession}")
    obs = positions.loc[barcodes]
    library = np.asarray(counts.sum(axis=1), dtype=float).ravel()
    keep = obs.in_tissue.eq(1).to_numpy() & (library > 0)
    obs = obs.loc[keep].copy()
    indices = pd.Index(genes).get_indexer(panel)
    if (indices < 0).any():
        raise ValueError(f"Missing gene from the common panel in {accession}")
    matrix = counts[keep][:, indices].toarray()
    logged = np.log1p(matrix * (10000.0 / library[keep, None]))
    basis = make_nmf_basis(logged, rank=6, seed=20261127)
    target = panel.index("POSTN")
    obs["patient_id"], obs["section_id"], obs["exposure"] = donor, accession, 1.0
    data = ad.AnnData(X=matrix[:, [target]], obs=obs, var=pd.DataFrame(index=["POSTN"]))
    xy, _, mesh = coordinates(data, obs, np.arange(len(obs)), "visium",
                              SimpleNamespace(spot_spacing_um=100.0, microns_per_unit=None))
    data.obsm["spatial"] = xy
    data.obsm["composition"] = basis
    data.uns["spatial_unit"] = "um"
    data.layers["log1p_cp10k"] = logged[:, [target]]
    table = pw.analyze_section(data, [250, 600, 1400], mesh=mesh, layer="log1p_cp10k",
                               counts=False, reference="none", nugget_power=2,
                               trace_options={"mode": "auto", "probes": 96, "seed": 20261127},
                               block_size=128).set_index("wavelength")
    energies = table.loc[[250, 1400], "debiased"]
    if not np.isfinite(energies).all() or not table.loc[[250, 1400], "eligible"].all():
        raise ValueError(f"Both wavelengths must be estimable for {donor}")
    return {"accession": accession, "patient": donor, "stage": stage, "spots": len(obs),
            "energy_250": float(energies[250]), "energy_1400": float(energies[1400]),
            "coarse_minus_fine": float(energies[1400] - energies[250])}


def main():
    panel_path = ROOT / "results/v2_cohort5_paired_gene_tests.tsv"
    discovery = pd.read_csv(panel_path, sep="\t").set_index("gene")
    listing = requests.get(FILE_LIST, timeout=(15, 45))
    listing.raise_for_status()
    sizes = pd.read_csv(StringIO(listing.text), sep="\t").set_index("Name").Size.to_dict()
    with TemporaryDirectory(prefix="physwave_gse189487_") as scratch:
        root = Path(scratch)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {acc: pool.submit(download_section, root / acc, sizes, acc) for acc in SAMPLES}
            sources = {acc: job.result() for acc, job in jobs.items()}
        common = set(discovery.index)
        for acc in SAMPLES:
            with gzip.open(root / acc / "features.tsv.gz", "rt", encoding="utf-8") as features:
                frame = pd.read_csv(features, sep="\t", header=None, keep_default_na=False)
            common.intersection_update(frame.loc[frame[2].eq("Gene Expression"), 1])
        panel = sorted(common)
        with threadpool_limits(limits=1):
            rows = [analyze_donor(root / acc, acc, panel) for acc in SAMPLES]

    patients = pd.DataFrame(rows)
    columns = ["energy_250", "energy_1400", "coarse_minus_fine"]
    by_stage = patients.groupby("stage")[columns].mean()
    effect = by_stage.loc["IAC"] - by_stage.loc["AIS"]
    values = patients.coarse_minus_fine.to_numpy()
    contrasts = []
    for group in combinations(range(len(values)), 2):
        selected = np.zeros(len(values), dtype=bool)
        selected[list(group)] = True
        contrasts.append(values[selected].mean() - values[~selected].mean())
    extreme = np.abs(contrasts) >= abs(effect.coarse_minus_fine) - 1e-14
    result = {
        "dataset": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE189487",
        "design": "Exploratory unpaired comparison of two IAC and two AIS patients, one section each. TD3 and TD6 have MIA and were excluded by histology.",
        "endpoint": "POSTN only. Subtract the IAC-minus-AIS group difference at 250 um from the group difference at 1400 um. A positive contrast can occur when both group differences are negative.",
        "physical_calibration": "Classic Visium hexagonal array indices, nominal 100 um centre spacing.",
        "analysis": "Log1p CP10K from the section library. Fit rank-six NMF on the available discovery panel within each section. Use the signed debiased band energy with nugget power 2. Give each patient equal weight.",
        "test": "Exact two-sided test of the absolute difference in group means of the within-section 1400-minus-250 um contrast under all two-of-four label allocations.",
        "discovery_panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "discovery_panel_genes_available_for_nmf": len(panel),
        "discovery_panel_genes_missing": sorted(set(discovery.index) - common),
        "patients": rows, "iac_minus_ais": effect.to_dict(),
        "discovery_paired_coarse_minus_fine": -float(discovery.at["POSTN", "mean_250_minus_1400"]),
        "label_allocations": len(contrasts), "two_sided_permutation_p": float(extreme.mean()),
        "geo_file_list": FILE_LIST, "inputs": sources,
    }
    output = ROOT / "results/exploratory_postn_gse189487.json"
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(dir=output.parent) as work:
        temporary = Path(work) / output.name
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(output)
    print(patients.to_string(index=False))
    print(f"Coarse-minus-fine stage difference {effect.coarse_minus_fine:.7f}, "
          f"exact unpaired permutation p={extreme.mean():.4f}")


if __name__ == "__main__":
    main()
