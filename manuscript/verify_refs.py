"""Fetch and verify real BibTeX entries via Crossref API (zero hallucinated citations)."""
from __future__ import annotations

import json
from html import unescape
import re
import time
from pathlib import Path
from typing import Any
import requests

OUT_DIR = Path(__file__).resolve().parent

# Known DOIs for core spatial transcriptomics, spectral graph wavelet, and statistics references
CANDIDATE_REFS: list[dict[str, str]] = [
    {"key": "hammond2011wavelets", "doi": "10.1016/j.acha.2010.04.005"},
    {"key": "smyth2004limma", "doi": "10.2202/1544-6115.1027"},
    {"key": "benjamini1995fdr", "doi": "10.1111/j.2517-6161.1995.tb02031.x"},
    {"key": "love2014deseq2", "doi": "10.1186/s13059-014-0550-8"},
    {"key": "robinson2010edger", "doi": "10.1093/bioinformatics/btp616"},
    {"key": "squair2021confronting", "doi": "10.1038/s41467-021-25960-2"},
    {"key": "zhu2021sparkx", "doi": "10.1186/s13059-021-02404-0"},
    {"key": "palla2022squidpy", "doi": "10.1038/s41592-021-01358-2"},
    {"key": "weber2023nnsvg", "doi": "10.1038/s41467-023-39748-z"},
    {"key": "cai2024despace", "doi": "10.1093/bioinformatics/btae027"},
    {"key": "spade2024nar", "doi": "10.1093/nar/gkae962"},
    {"key": "celina2025natcomm", "doi": "10.1038/s41467-025-56280-4"},
    {"key": "despace2_2026", "doi": "10.1093/bioinformatics/btag450"},
    {"key": "stcompare2026", "doi": "10.1093/bioinformatics/btag644"},
    {"key": "tessera2026", "doi": "10.64898/2026.04.27.720955"},
    {"key": "maynard2021dlpfc", "doi": "10.1038/s41593-020-00787-0"},
    {"key": "chen2022advisium", "doi": "10.1186/s40478-022-01494-6"},
    {"key": "kwon2023visiumspg", "doi": "10.1089/genbio.2023.0019"},
    {"key": "wei2022artista", "doi": "10.1126/science.abp9444"},
    {"key": "bilous2026xenium", "doi": "10.1038/s41592-026-03089-8"},
    {"key": "yan2026tnbc", "doi": "10.1038/s41586-026-10469-9"},
    {"key": "peng2026luad", "doi": "10.1016/j.ccell.2025.10.004"},
    {"key": "zhu2022luad", "doi": "10.1038/s12276-022-00896-9"},
    {"key": "takano2024luad", "doi": "10.1038/s41467-024-54671-7"},
]

# Verified classic non-DOI reference (Scandinavian Journal of Statistics, JSTOR 4615733)
MANUAL_VERIFIED_BIB = [
    """@article{holm1979,
  author = {Holm, Sture},
  title = {{A Simple Sequentially Rejective Multiple Test Procedure}},
  journal = {Scandinavian Journal of Statistics},
  year = {1979},
  volume = {6},
  number = {2},
  pages = {65--70},
  url = {https://www.jstor.org/stable/4615733},
}"""
]


def _escape_bib(text: str) -> str:
    text = unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\s+", " ", text)
    return text.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%").strip()


def fetch_crossref(doi: str) -> dict[str, Any] | None:
    url = f"https://api.crossref.org/works/{doi}"
    headers = {"User-Agent": "PhysWavePaperVerifier/0.1 (mailto:independent@example.org)"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code == 200:
            return r.json().get("message")
    except Exception as exc:
        return {"_error": str(exc)}
    return None


def msg_to_bibtex(key: str, msg: dict[str, Any]) -> str:
    authors_list = msg.get("author") or []
    authors = " and ".join(
        f"{a.get('family', '')}, {a.get('given', '')}".strip(", ")
        for a in authors_list
        if a.get("family") or a.get("name")
    )
    if not authors:
        authors = "Unknown"
    title = (msg.get("title") or ["Untitled"])[0]
    journal = (msg.get("container-title") or msg.get("institution", [{}])[0].get("name", "Preprint") or ["Preprint"])
    if isinstance(journal, list):
        journal = journal[0] if journal else "Preprint"
    year = ""
    for field in ("published-print", "published-online", "issued", "created"):
        parts = msg.get(field, {}).get("date-parts", [[None]])
        if parts and parts[0] and parts[0][0]:
            year = str(parts[0][0])
            break
    vol = msg.get("volume", "")
    issue = msg.get("issue", "")
    page = msg.get("page", "") or msg.get("article-number", "")
    doi = msg.get("DOI", "")

    lines = [
        f"@article{{{key},",
        f"  author = {{{_escape_bib(authors)}}},",
        f"  title = {{{{{_escape_bib(title)}}}}},",
        f"  journal = {{{_escape_bib(str(journal))}}},",
        f"  year = {{{year}}},",
    ]
    if vol:
        lines.append(f"  volume = {{{_escape_bib(str(vol))}}},")
    if issue:
        lines.append(f"  number = {{{_escape_bib(str(issue))}}},")
    if page:
        lines.append(f"  pages = {{{_escape_bib(str(page))}}},")
    if doi:
        lines.append(f"  doi = {{{doi}}},")
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    audit: list[dict[str, Any]] = []
    bib_blocks: list[str] = []
    for item in CANDIDATE_REFS:
        key, doi = item["key"], item["doi"]
        msg = fetch_crossref(doi)
        if msg and "_error" not in msg:
            title = (msg.get("title") or [""])[0]
            journal = (msg.get("container-title") or [""])[0] if isinstance(msg.get("container-title"), list) else ""
            year = (msg.get("issued", {}).get("date-parts", [[None]])[0] or [None])[0]
            audit.append({"key": key, "doi": doi, "status": "VERIFIED", "year": year,
                          "journal": unescape(journal), "title": unescape(title)})
            bib_blocks.append(msg_to_bibtex(key, msg))
        else:
            audit.append({"key": key, "doi": doi, "status": "FAILED", "error": (msg or {}).get("_error", "HTTP non-200")})
        time.sleep(0.15)

    bib_blocks.extend(MANUAL_VERIFIED_BIB)
    audit.append({"key": "holm1979", "doi": "JSTOR:4615733", "status": "VERIFIED", "year": 1979, "journal": "Scandinavian Journal of Statistics", "title": "A Simple Sequentially Rejective Multiple Test Procedure"})
    verified = sum(1 for a in audit if a["status"] == "VERIFIED")
    failed = [a["key"] for a in audit if a["status"] != "VERIFIED"]
    print(f"CITATION_AUDIT: {verified}/{len(audit)} verified. Failed: {failed}")
    if failed:
        raise SystemExit("Incomplete lookup. Retry to regenerate the bibliography.")
    (OUT_DIR / "references.bib").write_text("\n\n".join(bib_blocks) + "\n", encoding="utf-8")
    (OUT_DIR / "citation_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
