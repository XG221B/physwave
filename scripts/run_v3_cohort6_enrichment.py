"""Self-contained patient-level Hallmark permutation tests for GSE278936 (39 prostate cancer patients).
Preserves full inter-gene and across-wavelength correlation by permuting patient labels jointly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

from run_v2_cohort5_enrichment import hallmark_sets
from stage_luad_validation import atomic_json

ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = ROOT / "results" / "v3_cohort6_patient_energies.npz"
OUT_PATH = ROOT / "results" / "v3_cohort6_gse278936_enrichment.json"


def two_group_self_contained_pathways(
    vals: np.ndarray,  # (n_patients, n_genes, n_bands)
    is_case: np.ndarray,
    genes: np.ndarray,
    pathways: dict[str, set[str]],
    *,
    min_members: int = 10,
    n_perm: int = 4999,
    seed: int = 20261212,
) -> list[dict]:
    n_pat = len(vals)
    n1 = int(is_case.sum())
    # Standardize each gene-band across all patients (label-invariant)
    centered = vals - vals.mean(axis=0, keepdims=True)
    sd = vals.std(axis=0, ddof=1, keepdims=True)
    z = np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 1e-12)

    # For each pathway, statistic = mean squared standardized group-mean difference across (gene, band)
    # Using contrast vector c_i = +1/n1 for case, -1/n0 for ctrl:
    # (c^T z)^2 summed over members & bands / M = c^T G c
    n0 = n_pat - n1
    c_obs = np.where(is_case, 1.0 / n1, -1.0 / n0)

    rows = []
    grams = []
    for name, members in sorted(pathways.items()):
        mask = np.isin(genes, list(members))
        if int(mask.sum()) < min_members:
            continue
        cols = z[:, mask, :].reshape(n_pat, -1)
        G = (cols @ cols.T) / cols.shape[1]
        stat_obs = float(c_obs @ G @ c_obs)
        rows.append({"pathway": name, "background_overlap": int(mask.sum()), "statistic": stat_obs})
        grams.append(G)

    if not rows:
        return []

    rng = np.random.default_rng(seed)
    n_sets = len(rows)
    G_stack = np.stack(grams, axis=0)  # (S, P, P)
    obs_vec = np.array([r["statistic"] for r in rows], dtype=float)
    hits = np.zeros(n_sets, dtype=np.int64)

    batch = 500
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        C = np.full((b, n_pat), -1.0 / n0, dtype=float)
        for k in range(b):
            idx = rng.choice(n_pat, size=n1, replace=False)
            C[k, idx] = 1.0 / n1
        # scores[k, s] = C[k] @ G_stack[s] @ C[k]
        # einsum('bi,sij,bj->bs', C, G_stack, C)
        scores = np.einsum("bi,sij,bj->bs", C, G_stack, C, optimize=True)
        hits += (scores >= obs_vec[None, :] - 1e-12).sum(axis=0)
        done += b

    pvals = (hits + 1.0) / (n_perm + 1.0)
    qvals = false_discovery_control(pvals, method="bh")
    for r, p, q in zip(rows, pvals, qvals):
        r["p"] = float(p)
        r["q"] = float(q)
    rows.sort(key=lambda r: (r["p"], -r["statistic"], r["pathway"]))
    return rows


def main() -> None:
    data = np.load(NPZ_PATH, allow_pickle=True)
    genes = data["genes"].astype(str)
    groups = data["groups"].astype(str)
    centers = data["centers"].astype(str)
    vals = data["nmf_debiased"]
    is_neadt = groups == "NEADT"
    pathways = hallmark_sets()

    res_all = two_group_self_contained_pathways(vals, is_neadt, genes, pathways, n_perm=4999, seed=20261212)
    tamp = centers == "Tampere"
    res_tamp = two_group_self_contained_pathways(vals[tamp], is_neadt[tamp], genes, pathways, n_perm=4999, seed=20261213)

    out = {
        "accession": "GSE278936",
        "n_patients": int(len(groups)),
        "n_tested_genes": int(len(genes)),
        "n_sets_tested": len(res_all),
        "permutations": 4999,
        "all_39_patients_bh05": sum(1 for r in res_all if r["q"] < 0.05),
        "tampere_28_patients_bh05": sum(1 for r in res_tamp if r["q"] < 0.05),
        "all_39_patients": res_all,
        "tampere_28_patients": res_tamp,
    }
    atomic_json(OUT_PATH, out)
    print(f"GSE278936 Hallmark enrichment: {out['all_39_patients_bh05']}/{out['n_sets_tested']} BH<0.05 (all 39), "
          f"{out['tampere_28_patients_bh05']}/{len(res_tamp)} BH<0.05 (Tampere 28)")
    for r in res_all[:10]:
        print(f"  {r['pathway']:45s} k={r['background_overlap']:3d} stat={r['statistic']:.3f} p={r['p']:.4g} q={r['q']:.4g}")


if __name__ == "__main__":
    main()
