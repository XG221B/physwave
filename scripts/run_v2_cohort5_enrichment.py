"""Competitive Hallmark enrichment in the exact GSE307534 PhysWave test universe."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.stats import false_discovery_control, hypergeom, mannwhitneyu


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/v2_cohort5_gse307534_summary.json"
OUTPUT = ROOT / "results/v2_cohort5_gse307534_enrichment.json"
GMT = ROOT / "data/reference/h.all.v2024.1.Hs.symbols.gmt"
URL = "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/" + GMT.name
DIGEST = "ee2463540042078bfa3f67828e1e223bb354446d9fbb4d22845866835ba5c772"


def hallmark_sets():
    if GMT.exists():
        data = GMT.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("MSigDB 2024.1.Hs Hallmark GMT checksum mismatch")
    if not GMT.exists():
        GMT.parent.mkdir(parents=True, exist_ok=True)
        GMT.write_bytes(data)
    pathways = {}
    for line in data.decode().splitlines():
        name, _, *symbols = line.split("\t")
        pathways[name] = set(symbols)
    return pathways


def adjust(rows):
    q = false_discovery_control([r["p"] for r in rows], method="bh")
    for r, value in zip(rows, q):
        r["q"] = float(value)
    return sorted(rows, key=lambda r: (r["p"], r["pathway"]))


def main():
    raw = SUMMARY.read_bytes()
    summary = json.loads(raw)
    table = summary["per_gene_table"]
    genes = np.array([r["gene"] for r in table])
    n = len(genes)
    if n != 2021 or len(set(genes)) != n or n != summary["n_tested_genes"]:
        raise ValueError("Expected the complete 2,021 distinct tested symbols")

    def probabilities(key):
        values = np.array([r[key] for r in table], dtype=float)
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError(f"Invalid or missing values in {key}")
        return values

    eb = probabilities("min_eb_p")
    if np.any(eb == 0):
        raise ValueError("Unbounded -log10 score")
    scores = -np.log10(eb)
    eb_screen = false_discovery_control(eb, method="bh") < 0.05
    rand_nominal = probabilities("p_rand") < 0.01
    eb_nominal = eb < 0.005
    non_de = (probabilities("edger_fdr") >= 0.05) & (probabilities("deseq2_fdr") >= 0.05)
    screens = {
        "min_eb_bh": ("BH(min_eb_p) < 0.05 across all tested genes", eb_screen),
        "rand_nominal": ("p_rand < 0.01", rand_nominal),
        "eb_nominal": ("min_eb_p < 0.005", eb_nominal),
        "joint_nominal": ("p_rand < 0.01 AND min_eb_p < 0.005", rand_nominal & eb_nominal),
        "min_eb_bh_non_de": ("min_eb_bh AND both mean-DE FDRs >= 0.05", eb_screen & non_de),
        "joint_nominal_non_de": ("joint_nominal AND both mean-DE FDRs >= 0.05", rand_nominal & eb_nominal & non_de),
    }
    ora = {key: {"definition": label, "n_genes": int(mask.sum()),
                 "genes": sorted(genes[mask]), "pathways": []}
           for key, (label, mask) in screens.items()}
    ranked = []
    for name, members in hallmark_sets().items():
        inside = np.isin(genes, list(members))
        m = int(inside.sum())
        base = {"pathway": name, "background_overlap": m}
        for key, (_, mask) in screens.items():
            hits = sorted(genes[inside & mask])
            p = hypergeom.sf(len(hits) - 1, n, m, ora[key]["n_genes"])
            ora[key]["pathways"].append(dict(base, hits=hits, k=len(hits), p=float(p)))
        if m >= 10:
            u, p = mannwhitneyu(scores[inside], scores[~inside], alternative="two-sided",
                                method="asymptotic", use_continuity=True)
            indices = sorted(np.flatnonzero(inside), key=lambda i: (eb[i], genes[i]))
            ranked.append(dict(base, u=float(u), rank_biserial=float(2*u/(m*(n-m))-1),
                               p=float(p), leading_genes=[genes[i] for i in indices[:3]]))
    for family in ora.values():
        family["pathways"] = adjust(family["pathways"])
    result = {
        "accession": summary["accession"], "background_n": n,
        "background": "All per_gene_table symbols, including genes absent from Hallmark; exact case-sensitive match.",
        "summary_sha256": hashlib.sha256(raw).hexdigest(), "gmt_url": URL, "gmt_sha256": DIGEST,
        "eb_screen_note": "BH of per-gene minima is an exploratory screen unadjusted for wavelength selection. "
                          "The published per-wavelength BH union uses separate wavelength-specific p-values.",
        "ora_method": "Exact upper hypergeometric tail; BH across all 50 Hallmarks separately for each screen.",
        "rank_method": "Two-sided asymptotic Mann-Whitney U with tie and continuity correction on -log10(min_eb_p), "
                       "members vs all remaining genes. BH across Hallmarks with >=10 tested members. "
                       "Positive rank-biserial indicates stronger spatial evidence; leading genes are the three "
                       "members with smallest min_eb_p. Tests assume exchangeable genes and ignore intergene correlation.",
        "ora": ora, "ranked": adjust(ranked),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.name}: {n} genes, {len(ranked)} eligible ranked sets")


if __name__ == "__main__":
    main()
