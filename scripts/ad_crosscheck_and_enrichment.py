"""Cross-compare GSE220442 PhysWave discoveries with Pseudobulk DE & Naive baseline, and run rank-sum enrichment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(os.environ.get("PHYSWAVE_ROOT", Path(__file__).resolve().parents[1]))
RES_PATH = ROOT / "results/ad_gse220442_physwave.json"
PB_PATH = ROOT / "data/derived/baselines_GSE220442/pseudobulk_table.csv.gz"
NAIVE_PATH = ROOT / "data/derived/baselines_GSE220442/naive_table.csv.gz"
MORAN_PATH = ROOT / "data/derived/baselines_GSE220442/moran_table.csv.gz"
OUT_JSON = ROOT / "results/ad_gse220442_crosscheck.json"


def main() -> None:
    d = json.loads(RES_PATH.read_text(encoding="utf-8"))
    en = d["methods"]["nugget_p2"]["energy"]
    df_bands = pd.DataFrame(en["bands"])
    df_fvc = pd.DataFrame(en["fine_vs_coarse"])

    pb = pd.read_csv(PB_PATH)
    naive = pd.read_csv(NAIVE_PATH)
    moran = pd.read_csv(MORAN_PATH)
    print("PB cols:", list(pb.columns), "rows:", len(pb))
    print("NAIVE cols:", list(naive.columns), "rows:", len(naive))
    print("MORAN cols:", list(moran.columns), "rows:", len(moran))

    # Best EB p-value per gene across the 3 physical wavelengths
    best_pw = df_bands.sort_values("eb_p").drop_duplicates("gene").set_index("gene")
    fvc_idx = df_fvc.set_index("gene")

    pb_g = next(c for c in ["gene", "feature"] if c in pb.columns)
    pb_p = next(c for c in ["eb_p", "ebayes_p", "p_ebayes", "pvalue_ebayes", "pvalue", "p_value", "p"] if c in pb.columns)
    pb_q = next((c for c in ["eb_fdr", "ebayes_fdr", "fdr_ebayes", "q_ebayes", "fdr", "q_bh", "padj"] if c in pb.columns), None)
    pb_fc = next((c for c in ["logFC_pseudobulk", "log2fc", "logFC", "effect", "beta", "diff"] if c in pb.columns), None)
    print(f"Using PB cols: gene={pb_g}, p={pb_p}, q={pb_q}, fc={pb_fc}")

    pb_idx = pb.set_index(pb_g)
    common = best_pw.index.intersection(pb_idx.index)
    merged = pd.DataFrame({
        "gene": common,
        "pw_wavelength_um": best_pw.loc[common, "wavelength"].to_numpy(float),
        "pw_effect": best_pw.loc[common, "effect"].to_numpy(float),
        "pw_eb_t": best_pw.loc[common, "eb_t"].to_numpy(float),
        "pw_eb_p": best_pw.loc[common, "eb_p"].to_numpy(float),
        "fvc_effect": fvc_idx.loc[common, "effect"].to_numpy(float),
        "fvc_eb_t": fvc_idx.loc[common, "eb_t"].to_numpy(float),
        "fvc_eb_p": fvc_idx.loc[common, "eb_p"].to_numpy(float),
        "pb_p": pb_idx.loc[common, pb_p].to_numpy(float),
        "pb_q": pb_idx.loc[common, pb_q].to_numpy(float) if pb_q else np.nan,
        "pb_fc": pb_idx.loc[common, pb_fc].to_numpy(float) if pb_fc else np.nan,
    })

    valid = merged.dropna(subset=["pw_eb_p", "pb_p"])
    rho, rho_p = spearmanr(-np.log10(np.clip(valid["pw_eb_p"], 1e-12, 1.0)),
                           -np.log10(np.clip(valid["pb_p"], 1e-12, 1.0)))
    print(f"\nSpearman corr between PhysWave -log10(eb_p) and Pseudobulk -log10(p) across {len(valid)} genes: rho={rho:.4f} (p={rho_p:.4g})")

    # Quadrant counts (nominal p < 0.05)
    both_sig = valid[(valid["pw_eb_p"] < 0.05) & (valid["pb_p"] < 0.05)]
    pw_only = valid[(valid["pw_eb_p"] < 0.05) & (valid["pb_p"] >= 0.05)]
    pb_only = valid[(valid["pw_eb_p"] >= 0.05) & (valid["pb_p"] < 0.05)]
    mean_inv_strict = valid[(valid["pw_eb_p"] < 0.02) & (valid["pb_p"] > 0.20)].sort_values("pw_eb_p")

    print(f"Quadrants (p<0.05): Both={len(both_sig)}, Spatial only at nominal thresholds={len(pw_only)}, Pseudobulk-only={len(pb_only)}")
    print(f"Exploratory screen (PhysWave p<0.02 & Pseudobulk p>0.20): {len(mean_inv_strict)}")
    print(mean_inv_strict[["gene", "pw_wavelength_um", "pw_effect", "pw_eb_p", "pb_fc", "pb_p"]].head(20).to_string(index=False))

    # Check canonical AD genes explicitly
    ad_panel = ["APP", "APOE", "ITM2B", "NEFL", "HSP90AA1", "HSPB1", "HSPA1A", "GPX4", "PEBP1", "PTGDS", "GJA1", "GFAP", "CHI3L1", "SERPINA3", "MAPT", "CLU", "TREM2", "C1QA", "MBP", "PLP1", "OLIG1", "YWHAE", "CYP46A1", "HEPACAM"]
    ad_rows = valid[valid["gene"].isin(ad_panel)].sort_values("pw_eb_p")
    print("\n--- CANONICAL AD GENES: PHYSWAVE VS PSEUDOBULK ---")
    print(ad_rows[["gene", "pw_wavelength_um", "pw_eb_t", "pw_eb_p", "fvc_eb_p", "pb_fc", "pb_p"]].to_string(index=False))

    # Exact Mann-Whitney U enrichment of curated AD stress/proteostasis/neurodegeneration sets in PhysWave fine-vs-coarse |t| or +t
    gene_sets = {
        "Proteostasis_HSP": ["HSP90AA1", "HSP90AB1", "HSPA1A", "HSPA1B", "HSPA8", "HSPA9", "HSPB1", "HSPD1", "HSPE1", "DNAJB1", "DNAJB2", "DNAJA1", "CCT2", "CCT3", "CCT4", "CCT5", "CCT6A", "CCT7", "CCT8", "TCP1", "BAG3", "STIP1", "PTGES3"],
        "Ribosome_Translation": [g for g in valid["gene"] if g.startswith("RPL") or g.startswith("RPS")],
        "Mitochondrial_OXPHOS": [g for g in valid["gene"] if g.startswith("MT-") or g.startswith("NDUF") or g.startswith("COX") or g.startswith("ATP5") or g.startswith("UQCR")],
        "Myelin_Oligodendrocyte": ["MBP", "PLP1", "MOBP", "MOG", "MAG", "CNP", "CLDN11", "ERMN", "TF", "CRYAB", "OPALIN", "OLIG1", "OLIG2", "SIRT2", "OMG", "PTGDS", "PLEKHB1", "HEPACAM"],
        "AD_Amyloid_Tau_Synapse": ["APP", "APOE", "ITM2B", "MAPT", "NEFL", "NEFM", "NEFH", "YWHAE", "YWHAZ", "YWHAG", "PEBP1", "MAPK8IP1", "MAPK8IP3", "CLU", "STMN2", "SNAP25", "SYT1", "NRGN", "CAMK2A", "VSNL1", "OLFM1", "CYP46A1"],
    }
    enrich = []
    for sname, glist in gene_sets.items():
        in_set = valid["gene"].isin(glist)
        if in_set.sum() < 5:
            continue
        # Test enrichment in positive fine-vs-coarse shift (250 vs 1400 um) AND overall |pw_eb_t|
        u_fvc, p_fvc = mannwhitneyu(valid.loc[in_set, "fvc_eb_t"], valid.loc[~in_set, "fvc_eb_t"], alternative="two-sided")
        u_abs, p_abs = mannwhitneyu(valid.loc[in_set, "pw_eb_t"].abs(), valid.loc[~in_set, "pw_eb_t"].abs(), alternative="greater")
        enrich.append({
            "gene_set": sname,
            "n_in_panel": int(in_set.sum()),
            "median_fvc_t_in": float(valid.loc[in_set, "fvc_eb_t"].median()),
            "median_fvc_t_out": float(valid.loc[~in_set, "fvc_eb_t"].median()),
            "mwu_fvc_p": float(p_fvc),
            "median_abs_eb_t_in": float(valid.loc[in_set, "pw_eb_t"].abs().median()),
            "median_abs_eb_t_out": float(valid.loc[~in_set, "pw_eb_t"].abs().median()),
            "mwu_abs_p": float(p_abs),
        })
    print("\n--- MANN-WHITNEY U ENRICHMENT IN GSE220442 ---")
    print(pd.DataFrame(enrich).to_string(index=False))

    naive_fdr_col = next((c for c in naive.columns if "fdr" in c.lower() or "bh" in c.lower() or "q" in c.lower()), None)
    naive_dedup = naive.drop_duplicates("gene") if "gene" in naive.columns else naive
    naive_sig = int((naive_dedup[naive_fdr_col] < 0.05).sum()) if naive_fdr_col else None
    moran_fdr_col = next((c for c in moran.columns if "fdr" in c.lower() or "bh" in c.lower() or "q" in c.lower()), None)
    moran_sig = int((moran[moran_fdr_col] < 0.05).sum()) if moran_fdr_col else None

    out = {
        "screen_definition": "Minimum nominal spatial EB p over three bands; a nonsignificant pseudobulk result does not establish mean equivalence.",
        "n_common_genes": int(len(valid)),
        "spearman_pw_vs_pb_rho": float(rho),
        "spearman_pw_vs_pb_p": float(rho_p),
        "quadrants_p005": {
            "both": int(len(both_sig)),
            "physwave_only_mean_invariant": int(len(pw_only)),
            "pseudobulk_only": int(len(pb_only)),
        },
        "naive_spot_fdr005_count": naive_sig,
        "naive_spot_total_tests": int(len(naive_dedup)),
        "moran_fdr005_count": moran_sig,
        "strict_mean_invariant_top30": mean_inv_strict.head(30).to_dict("records"),
        "canonical_ad_genes": ad_rows.to_dict("records"),
        "enrichment": enrich,
        "merged_scatter": valid[["gene", "pw_wavelength_um", "pw_eb_t", "pw_eb_p", "fvc_eb_t", "fvc_eb_p", "pb_fc", "pb_p"]].to_dict("records"),
    }
    def _clean_json(obj):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, (np.floating, np.integer)):
            v = obj.item()
            return None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        return obj

    OUT_JSON.write_text(json.dumps(_clean_json(out), indent=2, allow_nan=False), encoding="utf-8")
    print("\nSAVED:", OUT_JSON)


if __name__ == "__main__":
    main()
