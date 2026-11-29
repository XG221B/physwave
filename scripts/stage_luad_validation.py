"""Stage the fresh-frozen DBKERO cohort and the four unused MIA/IAC pairs from GEO."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
import time

import requests
from urllib3.exceptions import HTTPError


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/Takano2024"
MANIFEST = ROOT / "results/v2_luad_takano_manifest.json"
CATALOGUE = "https://kero.hgc.jp/Ad-SpatialAnalysis_2024.html"
BASE = "https://kero.hgc.jp/cgi-bin/download/Ad-SpatialAnalysis_2024/Visium"
REPEATS = {"TSU-19": ("a-1", "a-2", "b-1", "b-2"), "TSU-20": ("1", "2"),
           "TSU-27": ("1", "2"), "TSU-28": ("1", "2")}
REQUIRED = {"matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz", "positions.csv", "scalefactors.json"}


def takano_sections():
    for stage, prefix, patients, centre in [
        ("IAC", "LUAD_No_", (1, 2, 3, 4, 5, 14, 16, 17), "NCC Hospital East"),
        ("AIS", "TSU-", (19, 20, 21, 22, 23, 24, 25, 26, 35), "Tsukuba"),
        ("MIA", "TSU-", (27, 28, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41), "Tsukuba"),
    ]:
        for number in patients:
            patient = f"{prefix}{number}"
            for repeat in REPEATS.get(patient, ("",)):
                section = f"{patient}_{repeat}" if repeat else patient
                yield {"section": section, "patient": patient, "stage": stage, "centre": centre,
                       "url": f"{BASE}/Visium_FF_{section}.tar.gz"}


def peng_sections():
    for donor, first in [(10, 9226189), (13, 9226195), (15, 9226199), (18, 9226205)]:
        for number, stage in [(first, "MIA"), (first + 1, "LUAD")]:
            acc = f"GSM{number}"
            name = f"{acc}_P{donor}_{stage}.tar.gz"
            yield {"section": acc, "patient": f"P{donor}", "stage": "IAC" if stage == "LUAD" else stage,
                   "centre": "Juntendo", "url": f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9226nnn/{acc}/suppl/{name}"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    with TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / path.name
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)


def extract_inputs(archive, folder):
    selected = {}
    positions = {}
    with tarfile.open(archive, mode="r|gz", bufsize=1 << 20) as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.name.startswith("._"):
                continue
            if path.parent.name == "filtered_feature_bc_matrix" and path.name in REQUIRED:
                name = path.name
            elif path.parent.name == "spatial" and path.name in ("tissue_positions_list.csv", "tissue_positions.csv"):
                name = path.name
            elif path.parent.name == "spatial" and path.name == "scalefactors_json.json":
                name = "scalefactors.json"
            else:
                continue
            if name in selected or name in positions:
                raise ValueError(f"Ambiguous archive input {member.name}")
            dest = folder / name
            with tar.extractfile(member) as inp, dest.open("wb") as out:
                shutil.copyfileobj(inp, out)
            if dest.stat().st_size != member.size:
                raise ValueError(f"Incomplete archive member {member.name}")
            record = {"member": member.name, "bytes": member.size, "sha256": digest(dest)}
            if name in ("tissue_positions.csv", "tissue_positions_list.csv"):
                positions[name] = record
            else:
                selected[name] = record
    if positions:
        preferred = "tissue_positions.csv" if "tissue_positions.csv" in positions else "tissue_positions_list.csv"
        if len(positions) == 2:
            with (folder / preferred).open(newline="", encoding="utf-8-sig") as new, (
                    folder / "tissue_positions_list.csv").open(newline="", encoding="utf-8-sig") as old:
                rows = csv.reader(new)
                header = next(rows)
                if header[0] != "barcode" or sorted(rows) != sorted(csv.reader(old)):
                    raise ValueError(f"The two coordinate tables in {archive.name} disagree")
        (folder / preferred).replace(folder / "positions.csv")
        selected["positions.csv"] = positions[preferred]
    if set(selected) != REQUIRED:
        raise ValueError(f"Missing inputs {REQUIRED - selected.keys()} in {archive.name}")
    return selected


def install_section(section, archive, work, dest):
    inputs = extract_inputs(archive, work)
    record = dict(section, archive_bytes=archive.stat().st_size, archive_sha256=digest(archive), inputs=inputs)
    dest.mkdir(exist_ok=True)
    for name in sorted(inputs):
        (work / name).replace(dest / name)
    atomic_json(dest / "source.json", record)
    return record


def stage(section, data):
    dest = data / section["section"]
    receipt = dest / "source.json"
    if receipt.is_file():
        old = json.loads(receipt.read_bytes())
        if (all(old.get(k) == v for k, v in section.items()) and set(old["inputs"]) == REQUIRED
                and all((dest / k).is_file() and digest(dest / k) == v["sha256"] for k, v in old["inputs"].items())):
            return old
    with TemporaryDirectory(prefix=".download-", dir=data) as scratch:
        work = Path(scratch)
        archive = work / "section.tar.gz"
        for attempt in range(3):
            try:
                with requests.get(section["url"], stream=True, timeout=(20, 120),
                                  headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    with archive.open("wb") as out:
                        shutil.copyfileobj(response.raw, out, length=1 << 20)
                return install_section(section, archive, work, dest)
            except (OSError, EOFError, tarfile.ReadError, requests.RequestException, HTTPError) as exc:
                if attempt == 2:
                    raise
                print(f"Retry {section['section']} after {type(exc).__name__}", flush=True)
                time.sleep(2 ** attempt)


def stage_series(items, data, manifest, metadata, workers):
    data.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(stage, item, data) for item in items]
        for job in as_completed(jobs):
            results.append(job.result())
            print(f"{len(results)}/{len(jobs)} {results[-1]['section']}", flush=True)
    atomic_json(manifest, dict(metadata, sections=sorted(results, key=lambda x: x["section"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cohort", choices=("takano", "peng", "both"), default="both")
    args = parser.parse_args()
    if args.cohort in ("peng", "both"):
        stage_series(peng_sections(), ROOT / "data/processed/GSE307534_MIA", ROOT / "results/v2_luad_disjoint_manifest.json",
                     {"source": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE307534",
                      "doi": "10.1016/j.ccell.2025.10.004",
                      "preparation": "Visium CytAssist FFPE. Every donor with MIA and IAC disjoint from the original 20."}, args.workers)
    if args.cohort in ("takano", "both"):
        stage_series(takano_sections(), DATA, MANIFEST, {"source": CATALOGUE, "doi": "10.1038/s41467-024-54671-7",
                     "preparation": "all fresh-frozen Visium sections in the study catalogue"}, args.workers)
