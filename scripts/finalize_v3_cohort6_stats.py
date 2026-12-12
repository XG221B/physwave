"""Recompute GSE278936 patient-level randomization statistics at high resolution (19,999 draws)
from the cached results/v3_cohort6_patient_energies.npz and update summary + gene TSV.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import physwave as pw
from run_v3_cohort6_prostate_gse278936 import two_group_rand_suite
from stage_luad_validation import atomic_json

NPZ_PATH = ROOT / "results" / "v3_cohort6_patient_energies.npz"
SUMMARY_PATH = ROOT / "results" / "v3_cohort6_gse278936_summary.json"
TSV_PATH = ROOT / "results" / "v3_cohort6_gene_tests.tsv"


def main() -> None:
    d = np.load(NPZ_PATH, allow_pickle=True)
    genes = d["genes"].astype(str).tolist()
    wavelengths = d["wavelengths"].astype(float).tolist()
    groups = d["groups"].astype(str)
    centers = d["centers"].astype(str)
    nmf_debiased = d["nmf_debiased"]
    mk_debiased = d["mk_debiased"]
    is_neadt = groups == "NEADT"

    n_perm = 19999
    print(f"Running {n_perm:,}-permutation patient randomization on GSE278936 (39 patients)...", flush=True)
    res_nmf = two_group_rand_suite(nmf_debiased, is_neadt, n_perm=n_perm, seed=20261212)
    res_mk = two_group_rand_suite(mk_debiased, is_neadt, n_perm=n_perm, seed=20261212)

    tamp_mask = centers == "Tampere"
    res_tamp = two_group_rand_suite(nmf_debiased[tamp_mask], is_neadt[tamp_mask], n_perm=n_perm, seed=20261213)
    res_tamp_mk = two_group_rand_suite(mk_debiased[tamp_mask], is_neadt[tamp_mask], n_perm=n_perm, seed=20261213)

    leuv_mask = (groups == "TRNA") | (centers == "UZ_Leuven")
    res_leuv = two_group_rand_suite(nmf_debiased[leuv_mask], is_neadt[leuv_mask], n_perm=n_perm, seed=20261214)

    old_tsv = pd.read_csv(TSV_PATH, sep="\t").set_index("gene").loc[genes]
    df_out = pd.DataFrame({
        "gene": genes,
        "p_omnibus": res_nmf["p_omni"],
        "q_omnibus": res_nmf["q_omni"],
        "diff_250": res_nmf["diff"][:, 0],
        "t_250": res_nmf["t"][:, 0],
        "p_250": res_nmf["p_band"][:, 0],
        "q_250": res_nmf["q_band"][:, 0],
        "eb_q_250": res_nmf["eb_q"][:, 0],
        "diff_600": res_nmf["diff"][:, 1],
        "t_600": res_nmf["t"][:, 1],
        "p_600": res_nmf["p_band"][:, 1],
        "q_600": res_nmf["q_band"][:, 1],
        "eb_q_600": res_nmf["eb_q"][:, 1],
        "diff_1400": res_nmf["diff"][:, 2],
        "t_1400": res_nmf["t"][:, 2],
        "p_1400": res_nmf["p_band"][:, 2],
        "q_1400": res_nmf["q_band"][:, 2],
        "eb_q_1400": res_nmf["eb_q"][:, 2],
        "fc_diff": res_nmf["fc_diff"],
        "fc_t": res_nmf["fc_t"],
        "p_fc": res_nmf["p_fc"],
        "q_fc": res_nmf["q_fc"],
        "tampere_p_omni": res_tamp["p_omni"],
        "tampere_q_omni": res_tamp["q_omni"],
        "mk_p_omni": res_mk["p_omni"],
        "mk_q_omni": res_mk["q_omni"],
        "mk_tampere_q_omni": res_tamp_mk["q_omni"],
        "edger_logfc": old_tsv["edger_logfc"].to_numpy(float),
        "edger_fdr": old_tsv["edger_fdr"].to_numpy(float),
        "deseq2_logfc": old_tsv["deseq2_logfc"].to_numpy(float),
        "deseq2_fdr": old_tsv["deseq2_fdr"].to_numpy(float),
        "domain_qlf_fdr": old_tsv["domain_qlf_fdr"].to_numpy(float),
    })
    df_out.to_csv(TSV_PATH, sep="\t", index=False)

    omni_mask = df_out["q_omnibus"] < 0.05
    band_union_mask = (df_out["q_250"] < 0.05) | (df_out["q_600"] < 0.05) | (df_out["q_1400"] < 0.05)
    eb_union_mask = (df_out["eb_q_250"] < 0.05) | (df_out["eb_q_600"] < 0.05) | (df_out["eb_q_1400"] < 0.05)
    mean_de_mask = (df_out["edger_fdr"] < 0.05) | (df_out["deseq2_fdr"] < 0.05)
    dom_mask = df_out["domain_qlf_fdr"] < 0.05

    # Direction concordance for both omnibus and coarse-band (1400 um) hits
    omni_idx = np.where(omni_mask.to_numpy())[0]
    best_band_omni = np.argmax(np.abs(res_nmf["t"][omni_idx]), axis=1) if len(omni_idx) else np.array([], dtype=int)
    tamp_same_dir_omni = int(sum(
        np.sign(res_tamp["diff"][g, b]) == np.sign(res_nmf["diff"][g, b])
        for g, b in zip(omni_idx, best_band_omni)
    ))
    leuv_same_dir_omni = int(sum(
        np.sign(res_leuv["diff"][g, b]) == np.sign(res_nmf["diff"][g, b])
        for g, b in zip(omni_idx, best_band_omni)
    ))

    coarse_idx = np.where((df_out["q_1400"] < 0.05).to_numpy())[0]
    coarse_down = int(sum(res_nmf["diff"][g, 2] < 0 for g in coarse_idx))
    tamp_same_dir_coarse = int(sum(np.sign(res_tamp["diff"][g, 2]) == np.sign(res_nmf["diff"][g, 2]) for g in coarse_idx))
    leuv_same_dir_coarse = int(sum(np.sign(res_leuv["diff"][g, 2]) == np.sign(res_nmf["diff"][g, 2]) for g in coarse_idx))

    pw_only_omni = df_out[omni_mask & (~mean_de_mask)].sort_values("p_omnibus")
    pw_only_band = df_out[band_union_mask & (~mean_de_mask)].sort_values("p_omnibus")
    pw_only_mk = df_out[(df_out["mk_q_omni"] < 0.05) & (~mean_de_mask)].sort_values("mk_p_omni")

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary["permutations"] = n_perm
    summary["discoveries"].update({
        "physwave_rand_by_wl": {str(int(wl)): int((res_nmf["q_band"][:, b] < 0.05).sum()) for b, wl in enumerate(wavelengths)},
        "physwave_rand_union": int(band_union_mask.sum()),
        "physwave_rand_omnibus": int(omni_mask.sum()),
        "physwave_eb_by_wl": {str(int(wl)): int((res_nmf["eb_q"][:, b] < 0.05).sum()) for b, wl in enumerate(wavelengths)},
        "physwave_eb_union": int(eb_union_mask.sum()),
        "physwave_fine_vs_coarse_rand": int((res_nmf["q_fc"] < 0.05).sum()),
        "physwave_marker_omnibus": int((res_mk["q_omni"] < 0.05).sum()),
        "physwave_marker_by_wl": {str(int(wl)): int((res_mk["q_band"][:, b] < 0.05).sum()) for b, wl in enumerate(wavelengths)},
        "physwave_tampere_same_hospital_omnibus": int((res_tamp["q_omni"] < 0.05).sum()),
        "physwave_tampere_same_hospital_marker_omnibus": int((res_tamp_mk["q_omni"] < 0.05).sum()),
        "omni_same_direction_tampere": tamp_same_dir_omni,
        "omni_same_direction_leuven": leuv_same_dir_omni,
        "coarse_hits_decreased_under_adt": coarse_down,
        "coarse_same_direction_tampere": tamp_same_dir_coarse,
        "coarse_same_direction_leuven": leuv_same_dir_coarse,
        "physwave_omni_not_in_mean_de": int(len(pw_only_omni)),
        "physwave_band_union_not_in_mean_de": int(len(pw_only_band)),
        "physwave_marker_omni_not_in_mean_de": int(len(pw_only_mk)),
        "physwave_omni_not_in_domain_qlf": int((omni_mask & (~dom_mask)).sum()),
        "physwave_band_union_not_in_domain_qlf": int((band_union_mask & (~dom_mask)).sum()),
    })
    summary["top_omnibus_genes"] = df_out[omni_mask].sort_values(["p_omnibus", "q_1400"]).head(30).to_dict(orient="records")
    summary["top_band_union_genes"] = df_out[band_union_mask].sort_values(["q_1400", "q_600"]).head(30).to_dict(orient="records")
    summary["top_physwave_only_spatial_genes"] = pw_only_band.head(20).to_dict(orient="records")
    summary["top_marker_only_spatial_genes"] = pw_only_mk.head(20).to_dict(orient="records")
    summary["top_fine_vs_coarse_genes"] = df_out[df_out["q_fc"] < 0.05].sort_values("p_fc").head(20).to_dict(orient="records")
    atomic_json(SUMMARY_PATH, summary)

    print(json.dumps(summary["discoveries"], indent=2))
    print("Top omnibus (NMF-6):", [g["gene"] for g in summary["top_omnibus_genes"]])
    print("Top band union (NMF-6):", [g["gene"] for g in summary["top_band_union_genes"]])
    print("Band-union outside mean DE:", [g["gene"] for g in summary["top_physwave_only_spatial_genes"]])
    print("Marker-omnibus outside mean DE:", [g["gene"] for g in summary["top_marker_only_spatial_genes"][:15]])


if __name__ == "__main__":
    main()
