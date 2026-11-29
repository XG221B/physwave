"""Check ARTISTA coordinate units against native cell-assigned DNBs and the manufacturer's chip table."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zlib

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.spatial.distance import pdist


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/stereoseq_stds0000056_calibration.json"
TABLE = "https://raw.githubusercontent.com/STOmics/geftools/91998d84dd7a2f311304aca7f44122512bce8eae/utils.cpp"
BASE = "https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000056/Cell_matrix"
PREFIX_BYTES = 524288


def check_section(raw, pitch_table):
    with h5py.File(raw) as file:
        batch, = [k for k in file["uns"] if k.startswith("Injury_")]
        chip = batch.split("_", 3)[-1]
        native = file["obsm/X_spatial"][:]
        registered = file["obsm/spatial"][:]
        cell_ids = [int(k.decode().split(".")[-1]) for k in file["obs/_index"][:]]
    match = max((p for p in pitch_table if chip.startswith(p)), key=len)
    pitch = pitch_table[match]
    url = f"{BASE}/{raw.stem}_scgem.csv.gz"
    with requests.get(url, headers={"Range": f"bytes=0-{PREFIX_BYTES-1}"}, stream=True, timeout=40) as reply:
        reply.raise_for_status()
        if reply.status_code == 206 and not reply.headers["Content-Range"].startswith("bytes 0-"):
            raise ValueError(f"Unexpected byte range for {url}")
        data = reply.raw.read(PREFIX_BYTES)
    assert len(data) == PREFIX_BYTES
    prefix = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(data)
    prefix = prefix[:prefix.rfind(b"\n")+1]
    delimiter = "," if b"," in prefix.splitlines()[0] else "\t"
    spots = pd.read_csv(io.BytesIO(prefix), sep=delimiter)
    by_cell = spots.groupby("cell")[["x", "y"]]
    centroids = by_cell.mean().loc[by_cell.size() >= 3]
    joined = pd.DataFrame(registered, index=cell_ids).join(centroids, how="inner").sort_index()
    assert len(joined) >= 180 and joined.index.is_unique
    sampled = joined.iloc[np.linspace(0, len(joined)-1, 180).astype(int)]
    d_registered = pdist(sampled.iloc[:, :2])
    d_dnb = pdist(sampled[["x", "y"]])
    assert (d_dnb > 0).all()
    ratio = np.median(d_registered / d_dnb)
    corr = np.corrcoef(d_registered, d_dnb)[0, 1]
    # A partial set of captured molecules estimates the centroid with sampling error.
    assert .99 < ratio < 1.01 and corr > .99
    chosen = np.linspace(0, len(native)-1, 180).astype(int)
    np.testing.assert_allclose(pdist(registered[chosen]), pdist(native[chosen]), atol=1e-6)
    return dict(section=raw.stem, chip=chip, prefix_match=match, pitch_nm=pitch, gem_url=url,
                compressed_prefix_sha256=hashlib.sha256(data).hexdigest(), gem_rows=len(spots),
                matched_cells=len(joined), sampled_cells=len(sampled), sampled_distances=len(d_dnb),
                median_registered_per_gem_distance=float(ratio), distance_pearson=float(corr))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the public-input calibration record")
    args = parser.parse_args()
    response = requests.get(TABLE, timeout=40)
    response.raise_for_status()
    entries = re.findall(r'\{"([A-Z0-9]+)",\s*(\d+)\}', response.text)
    pitch_table = {prefix: int(nm) for prefix, nm in entries}
    rows = [check_section(ROOT / "data/raw/STDS0000056" / f"{day}DPI_{rep}.h5ad", pitch_table)
            for day in (2, 15) for rep in (1, 2, 3)]
    assert {r["pitch_nm"] for r in rows} == {500}
    record = dict(chip_table_url=TABLE, chip_table_sha256=hashlib.sha256(response.content).hexdigest(),
                  gem_prefix_bytes=PREFIX_BYTES, description="Pairwise distances across 180 matched CELL identifiers per section, "
                  "compared with native DNB coordinates averaged over cell-assigned molecules in the public GEM prefix.",
                  sections=rows)
    if args.write:
        RESULT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        stored = json.loads(RESULT.read_bytes())
        for old, row in zip(stored["sections"], rows):
            for key in ("median_registered_per_gem_distance", "distance_pearson"):
                np.testing.assert_allclose(row[key], old[key], rtol=1e-12)
                row[key] = old[key]
        assert stored == record
        for row in rows:
            name = row["section"]
            with h5py.File(ROOT / "data/raw/STDS0000056" / f"{name}.h5ad") as raw, h5py.File(
                ROOT / "data/processed/STDS0000056" / f"STDS0000056_{name}.h5ad"
            ) as staged:
                np.testing.assert_allclose(staged["obsm/spatial"][:], raw["obsm/spatial"][:] * row["pitch_nm"]/1000)
    print("Six ARTISTA sections verified against cell-assigned DNBs and chip-specific physical pitch.")


if __name__ == "__main__":
    main()
