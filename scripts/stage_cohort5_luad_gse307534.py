"""Stage Cohort 5: GSE307534 (Peng et al., Cancer Cell 2026, DOI: 10.1016/j.ccell.2025.10.004).
20 strictly paired human patients with FFPE Visium CytAssist sections of pre-invasive lung lesions (AAH/AIS)
and paired invasive lung adenocarcinoma (LUAD).
Downloads each GSM .tar.gz, verifies SHA-256, extracts only counts + spatial geometry files, and deletes raw tarballs.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import requests
from stage_luad_validation import atomic_json, digest

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed" / "GSE307534"
MANIFEST_PATH = ROOT / "results" / "v2_cohort5_gse307534_manifest.json"


def fetch_paired_metadata() -> list[dict]:
    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE307534&targ=gsm&form=text&view=brief"
    txt = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="ignore")
    gsms = txt.split("^SAMPLE = ")[1:]
    all_recs = []
    pat_stages: dict[str, set[str]] = {}
    for g in gsms:
        lines = g.splitlines()
        acc = lines[0].strip()
        title = next((l.split(" = ", 1)[1].strip() for l in lines if l.startswith("!Sample_title = ")), "")
        supps = [l.split(" = ", 1)[1].strip() for l in lines if l.startswith("!Sample_supplementary_file")]
        tar_ftp = next((u for u in supps if u.endswith(".tar.gz")), None)
        if not tar_ftp:
            continue
        m = re.search(r"P(\d+)_([A-Za-z]+)", tar_ftp)
        if not m:
            continue
        pid = f"P{m.group(1)}"
        stage = m.group(2)
        if stage not in ("AAH", "AIS", "LUAD"):
            continue
        group = "Preinvasive" if stage in ("AAH", "AIS") else "LUAD"
        pat_stages.setdefault(pid, set()).add(group)
        all_recs.append({
            "gsm": acc,
            "title": title,
            "patient_id": pid,
            "stage": stage,
            "group": group,
            "url": tar_ftp.replace("ftp://", "https://"),
            "filename": tar_ftp.split("/")[-1],
        })
    paired_pats = {p for p, gs in pat_stages.items() if gs == {"Preinvasive", "LUAD"}}
    return [r for r in all_recs if r["patient_id"] in paired_pats]


def download_and_extract(rec: dict) -> dict:
    out_dir = PROC_DIR / rec["gsm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = rec.get("file_checksums", {})
    if expected and all((out_dir / n).is_file() and digest(out_dir / n) == v["sha256"]
                        for n, v in expected.items()):
        return rec
    counts = {"features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"}
    geometry = {"scalefactors_json.json", "tissue_positions.csv", "tissue_positions_list.csv"}
    with TemporaryDirectory(dir=out_dir) as scratch:
        work = Path(scratch)
        archive = work / "section.tar.gz"
        for attempt in range(3):
            try:
                with requests.get(rec["url"], stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with archive.open("wb") as out:
                        for block in response.iter_content(1 << 20):
                            out.write(block)
                with tarfile.open(archive, "r|gz") as tar:
                    files = {}
                    for member in tar:
                        path = PurePosixPath(member.name)
                        name = path.name
                        if not member.isfile() or not ((path.parent.name == "filtered_feature_bc_matrix" and name in counts)
                                                       or (path.parent.name == "spatial" and name in geometry)):
                            continue
                        if name in files:
                            raise ValueError(f"More than one source for {name} in {archive}")
                        target = work / name
                        with tar.extractfile(member) as stream, target.open("wb") as out:
                            shutil.copyfileobj(stream, out)
                        files[name] = {"bytes": target.stat().st_size, "sha256": digest(target)}
                break
            except (requests.RequestException, OSError, tarfile.ReadError, EOFError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        if not counts.issubset(files) or "scalefactors_json.json" not in files or not any(n.startswith("tissue_positions") for n in files):
            raise ValueError(f"Incomplete counts or coordinates for {rec['gsm']}")
        if expected and any(files.get(n) != v for n, v in expected.items()):
            raise ValueError(f"GEO files disagree with the recorded checksums for {rec['gsm']}")
        for name in files:
            (work / name).replace(out_dir / name)
        if expected:
            return rec
        return dict(rec, bytes=archive.stat().st_size, sha256=digest(archive), file_checksums=files,
                    extracted_files=sorted(files), extracted_bytes=sum(v["bytes"] for v in files.values()))


def main() -> None:
    t0 = time.perf_counter()
    archived = json.loads(MANIFEST_PATH.read_bytes()) if MANIFEST_PATH.is_file() else {}
    recs = archived.get("sections") or fetch_paired_metadata()
    pats = sorted(set(r["patient_id"] for r in recs), key=lambda x: int(x[1:]))
    print(f"Found {len(recs)} paired sections across {len(pats)} patients in GSE307534; checking inputs with four workers...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_and_extract, r): r["gsm"] for r in recs}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  [OK] {res['gsm']} ({res['patient_id']} {res['stage']}): {res['bytes']/1024**2:.1f} MB -> {len(res['extracted_files'])} files")

    if archived and all(r.get("file_checksums") for r in recs):
        print("All recorded inputs verified against their member checksums.")
        return
    results.sort(key=lambda r: (int(r["patient_id"][1:]), r["group"], r["gsm"]))
    manifest = {
        "accession": "GSE307534",
        "citation": "Peng F et al. Multimodal spatial-omics reveal co-evolution of alveolar progenitors and proinflammatory niches in progression of lung precursor lesions. Cancer Cell (2026). doi:10.1016/j.ccell.2025.10.004",
        "pmid": "41202811",
        "n_sections": len(results),
        "n_paired_patients": len(pats),
        "n_preinvasive_sections": sum(1 for r in results if r["group"] == "Preinvasive"),
        "n_luad_sections": sum(1 for r in results if r["group"] == "LUAD"),
        "total_downloaded_bytes": sum(r["bytes"] for r in results),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "sections": results,
    }
    atomic_json(MANIFEST_PATH, manifest)
    print(f"DONE: {len(results)} sections across {len(pats)} paired patients, "
          f"{manifest['total_downloaded_bytes']/1024**3:.2f} GiB in {manifest['wall_seconds']} s")


if __name__ == "__main__":
    main()
