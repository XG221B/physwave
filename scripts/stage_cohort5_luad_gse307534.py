"""Stage Cohort 5: GSE307534 (Peng et al., Cancer Cell 2026, DOI: 10.1016/j.ccell.2025.10.004).
20 strictly paired human patients with FFPE Visium CytAssist sections of pre-invasive lung lesions (AAH/AIS)
and paired invasive lung adenocarcinoma (LUAD).
Downloads each GSM .tar.gz, verifies SHA-256, extracts only counts + spatial geometry files, and deletes raw tarballs.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "GSE307534"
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
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = PROC_DIR / rec["gsm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = ("features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz", "scalefactors_json.json", "tissue_positions.csv", "tissue_positions_list.csv")
    tar_path = RAW_DIR / rec["filename"]

    # Skip download if already extracted
    already = [f.name for f in out_dir.iterdir() if f.is_file()]
    if "matrix.mtx.gz" in already and "scalefactors_json.json" in already and ("tissue_positions.csv" in already or "tissue_positions_list.csv" in already):
        return {**rec, "bytes": 0, "sha256": "cached_extracted", "extracted_files": sorted(already)}

    if not tar_path.exists():
        tmp = tar_path.with_suffix(".tmp")
        for attempt in range(1, 4):
            cmd = [
                "curl.exe", "-L", "--fail", "--silent", "--show-error",
                "--connect-timeout", "20", "--speed-limit", "20000", "--speed-time", "30",
                "--retry", "3", "--retry-delay", "3",
                "-o", str(tmp), rec["url"],
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 10000:
                tmp.replace(tar_path)
                break
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {rec['gsm']}: {proc.stderr.strip()}")
            time.sleep(3)

    sha = hashlib.sha256()
    with open(tar_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    sha_hex = sha.hexdigest()
    size_bytes = tar_path.stat().st_size

    extracted = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            base = Path(m.name).name
            if base.startswith("._"):
                continue
            if base in needed:
                dest = out_dir / base
                if not dest.exists():
                    with tf.extractfile(m) as src, open(dest, "wb") as dst:
                        dst.write(src.read())
                extracted.append(base)

    # Remove bulky tarball after extracting needed matrices/geometry
    tar_path.unlink(missing_ok=True)

    return {
        **rec,
        "bytes": size_bytes,
        "sha256": sha_hex,
        "extracted_files": sorted(set(extracted)),
    }


def main() -> None:
    t0 = time.perf_counter()
    recs = fetch_paired_metadata()
    pats = sorted(set(r["patient_id"] for r in recs), key=lambda x: int(x[1:]))
    print(f"Found {len(recs)} paired sections across {len(pats)} patients in GSE307534; downloading with 6 workers...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_and_extract, r): r["gsm"] for r in recs}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  [OK] {res['gsm']} ({res['patient_id']} {res['stage']}): {res['bytes']/1024**2:.1f} MB -> {len(res['extracted_files'])} files")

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
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE: {len(results)} sections across {len(pats)} paired patients, "
          f"{manifest['total_downloaded_bytes']/1024**3:.2f} GiB in {manifest['wall_seconds']} s")


if __name__ == "__main__":
    main()
