"""Inspect real GSE220442 PhysWave results & compare with Pseudobulk DE."""
import json
from pathlib import Path
import pandas as pd

res_path = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_physwave.json")
exp_path = (Path(__file__).resolve().parent.parent / r"results\ad_gse220442_explorer.json")
pb_path = (Path(__file__).resolve().parent.parent / r"data\derived\baselines_GSE220442\pseudobulk_ebayes.csv")

d = json.loads(res_path.read_text(encoding="utf-8"))
e = json.loads(exp_path.read_text(encoding="utf-8"))

print("TOP KEYS:", list(d.keys()))
for k in ("primary", "secondary_raw", "boundary", "meta", "summary", "nugget_p2", "raw"):
    if k in d:
        v = d[k]
        print(f"  {k}:", list(v.keys()) if isinstance(v, dict) else type(v).__name__)

feats = e["features"]
print(f"\nExplorer features: {len(feats)}, wavelengths={e['wavelengths_um']}")
# Sort by EB p-value if present in main json, else explorer p-value
df_exp = pd.DataFrame([
    {
        "feature": f["feature"],
        "peak_um": f["peak_wavelength_um"],
        "delta_e_adj": f["delta_e_adj"],
        "fine_vs_coarse": f["fine_vs_coarse"],
        "comp_share": f["comp_share"],
        "boundary_d": f.get("boundary_d"),
        "pvalue": f["pvalue"],
        "fdr": f["fdr"],
    }
    for f in feats
])

# Also inspect primary/nugget_p2 EB p-values inside full JSON
prim = d.get("nugget_p2") or d.get("primary") or {}
for subk in ("eb", "moderated", "randomization", "fine_vs_coarse", "boundary", "omnibus"):
    if subk in prim:
        sv = prim[subk]
        print(f"  primary.{subk}:", list(sv.keys()) if isinstance(sv, dict) else type(sv).__name__)

print("\n--- TOP 25 BY EXPLORER P-VALUE ---")
print(df_exp.sort_values(["pvalue", "delta_e_adj"], ascending=[True, False]).head(25).to_string(index=False))

# Check EB significance counts in full json
if "eb" in prim and isinstance(prim["eb"], dict):
    for ek, ev in prim["eb"].items():
        if isinstance(ev, list) and len(ev) == len(feats):
            s = pd.Series(ev, index=df_exp["feature"])
            if "fdr" in ek or "q" in ek or "bh" in ek:
                print(f"\nEB {ek} < 0.05: {int((s < 0.05).sum())}, < 0.10: {int((s < 0.10).sum())}")
                print("  Top 15:", s.sort_values().head(15).to_dict())

# Compare with Pseudobulk DE if present
if pb_path.exists():
    pb = pd.read_csv(pb_path)
    print("\nPseudobulk columns:", list(pb.columns), "rows:", len(pb))
