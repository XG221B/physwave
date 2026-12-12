"""Stage Cohort 6: GSE278936 (Kiviaho et al., Nature Communications 2024, DOI: 10.1038/s41467-024-54364-1).
39 distinct primary human prostate cancer patients profiled with fresh-frozen 10x Visium:
  - 17 treatment-naive primary prostate cancer (TRNA, Tampere University Hospital)
  - 22 neoadjuvant-treated primary prostate cancer (NEADT: 11 Tampere bicalutamide/goserelin
    [NCT00293696] + 11 UZ Leuven degarelix/apalutamide [NCT03080116])
Downloads only counts + spatial geometry files per GSM, verifies SHA-256, and writes a manifest.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

import requests
from stage_luad_validation import atomic_json, digest

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed" / "GSE278936"
MANIFEST_PATH = ROOT / "results" / "v3_cohort6_gse278936_manifest.json"

NEEDED_SUFFIXES = {
    "barcodes.tsv.gz": ("barcodes.tsv.gz", False),
    "features.tsv.gz": ("features.tsv.gz", False),
    "matrix.mtx.gz": ("matrix.mtx.gz", False),
    "scalefactors_json.json.gz": ("scalefactors_json.json", True),
    "tissue_positions_list.csv.gz": ("tissue_positions_list.csv", True),
    "tissue_positions.csv.gz": ("tissue_positions.csv", True),
}


def fetch_prostate_metadata() -> list[dict]:
    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE278936&targ=gsm&form=text&view=brief"
    txt = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="ignore")
    gsms = txt.split("^SAMPLE = ")[1:]
    recs: list[dict] = []
    for g in gsms:
        lines = g.splitlines()
        acc = lines[0].strip()
        title = next((l.split(" = ", 1)[1].strip() for l in lines if l.startswith("!Sample_title = ")), "")
        chars = [l.split(" = ", 1)[1].strip() for l in lines if l.startswith("!Sample_characteristics_ch1 = ")]
        treatment = next((c.split(": ", 1)[1].strip() for c in chars if c.startswith("treatment:")), "")
        if title.startswith("Treatment-na"):
            group = "TRNA"
            center = "Tampere"
        elif title.startswith("Neoadjuvant-treated"):
            group = "NEADT"
            center = "UZ_Leuven" if "degarelix" in treatment.lower() or "apalutamide" in treatment.lower() else "Tampere"
        else:
            continue
        supps = [l.split(" = ", 1)[1].strip() for l in lines if l.startswith("!Sample_supplementary_file")]
        files = {}
        sample_code = None
        for u in supps:
            fname = u.rsplit("/", 1)[-1]
            for suf, (out_name, gunzip) in NEEDED_SUFFIXES.items():
                if fname.endswith(suf):
                    files[out_name] = {
                        "url": u.replace("ftp://", "https://"),
                        "source_name": fname,
                        "gunzip": gunzip,
                    }
                    if sample_code is None:
                        m = re.match(rf"^{re.escape(acc)}_(.+?)_{re.escape(suf)}$", fname)
                        if m:
                            sample_code = m.group(1)
        recs.append({
            "gsm": acc,
            "sample_code": sample_code or acc,
            "patient_id": sample_code or acc,
            "title": title,
            "group": group,
            "treatment": treatment,
            "center": center,
            "source_files": files,
        })
    return recs


def download_sample(rec: dict) -> dict:
    out_dir = PROC_DIR / rec["gsm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = rec.get("file_checksums", {})
    if expected and all((out_dir / n).is_file() and digest(out_dir / n) == v["sha256"]
                        for n, v in expected.items()):
        return rec
    checksums = {}
    for out_name, meta in rec["source_files"].items():
        target = out_dir / out_name
        tmp = out_dir / f".{out_name}.tmp"
        if target.is_file() and target.stat().st_size > 0 and not tmp.exists():
            checksums[out_name] = {"bytes": target.stat().st_size, "sha256": digest(target)}
            continue
        for attempt in range(4):
            try:
                with requests.get(meta["url"], stream=True, timeout=(20, 120)) as resp:
                    resp.raise_for_status()
                    if meta["gunzip"]:
                        raw = resp.content
                        data = gzip.decompress(raw)
                        tmp.write_bytes(data)
                    else:
                        with tmp.open("wb") as out:
                            for block in resp.iter_content(1 << 20):
                                out.write(block)
                tmp.replace(target)
                checksums[out_name] = {"bytes": target.stat().st_size, "sha256": digest(target)}
                break
            except Exception:
                if tmp.exists():
                    tmp.unlink()
                if attempt == 3:
                    raise
                time.sleep(2.0 * (attempt + 1))
    rec["file_checksums"] = checksums
    return rec


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if MANIFEST_PATH.is_file():
        old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        existing = {r["gsm"]: r for r in old.get("samples", [])}
    recs = fetch_prostate_metadata()
    for r in recs:
        if r["gsm"] in existing and "file_checksums" in existing[r["gsm"]]:
            r["file_checksums"] = existing[r["gsm"]]["file_checksums"]
    print(f"Staging {len(recs)} primary prostate Visium samples from GSE278936...")
    t0 = time.perf_counter()
    done = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_sample, r): r["gsm"] for r in recs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            done.append(res)
            mb = sum(v["bytes"] for v in res["file_checksums"].values()) / (1024 * 1024)
            print(f"[{i:2d}/{len(recs)}] {res['gsm']} ({res['sample_code']}, {res['group']}, {res['center']}): {mb:.1f} MB", flush=True)
    done.sort(key=lambda r: r["gsm"])
    manifest = {
        "accession": "GSE278936",
        "citation": "Kiviaho A et al. Single cell and spatial transcriptomics highlight the interaction of club-like cells with immunosuppressive myeloid cells in prostate cancer. Nature Communications 15, 9949 (2024). doi:10.1038/s41467-024-54364-1",
        "n_samples": len(done),
        "n_trna": sum(1 for r in done if r["group"] == "TRNA"),
        "n_neadt": sum(1 for r in done if r["group"] == "NEADT"),
        "n_tampere_trna": sum(1 for r in done if r["group"] == "TRNA" and r["center"] == "Tampere"),
        "n_tampere_neadt": sum(1 for r in done if r["group"] == "NEADT" and r["center"] == "Tampere"),
        "n_leuven_neadt": sum(1 for r in done if r["group"] == "NEADT" and r["center"] == "UZ_Leuven"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "samples": done,
    }
    atomic_json(MANIFEST_PATH, manifest)
    print(f"Done in {manifest['elapsed_seconds']}s -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
