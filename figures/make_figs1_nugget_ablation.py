"""Generate Supplementary Figure S1: Spectral High-Frequency Nugget Debiasing Tradeoff.
Reads 100% real measured metrics from D:/physwave_paper/results/sim_nugget_debias_ablation.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def main() -> None:
    apply_pub_style()
    data = json.loads((RES_DIR / "sim_nugget_debias_ablation.json").read_text(encoding="utf-8"))

    # Inspect structure flexibly
    recs = data.get("results") or data.get("scenarios") or []

    def _get(scenario: str, method_substr: str, metric_keys: list[str], effect=None, noise=None, channel: str = "energy") -> float:
        for r in recs:
            if r.get("scenario") != scenario:
                continue
            if r.get("channel") != channel:
                continue
            if effect is not None and r.get("effect") != effect:
                continue
            if noise is not None and abs(r.get("proportion_noise_sd", 0.0) - noise) > 1e-6:
                continue
            if r.get("method") == method_substr:
                m = r.get("metrics", r)
                for mk in metric_keys:
                    if mk in m:
                        return float(m[mk])
        raise KeyError(f"Missing {scenario} / {channel} / {method_substr} / {metric_keys} / eff={effect} / noise={noise}")

    # Discover exact method names
    methods_present = sorted(set(r["method"] for r in recs))
    print("ABLATION_METHODS:", methods_present)

    def _pick_name(cands: list[str]) -> str:
        for c in cands:
            if c in methods_present:
                return c
        for m in methods_present:
            for c in cands:
                if c.lower() in m.lower():
                    return m
        raise KeyError(f"Could not find {cands} in {methods_present}")

    m_raw = _pick_name(["PhysWave_raw", "PhysWave"])
    m_res = _pick_name(["PhysWave_excess_resid", "excess_resid"])
    m_p2 = _pick_name(["PhysWave_nugget_p2", "nugget_p2"])
    m_p4 = _pick_name(["PhysWave_nugget_p4", "nugget_p4"])
    m_mor = _pick_name(["Patient_MultiRadius_Moran", "Moran"])

    method_specs = [
        (m_raw, r"Raw $E_{\mathrm{adj}}$", PALETTE["neutral"]),
        (m_res, "Residual excess", PALETTE["control"]),
        (m_p2, r"HF-nugget ($p{=}2$)", PALETTE["physwave"]),
        (m_p4, r"HF-nugget ($p{=}4$)", PALETTE["boundary"]),
        (m_mor, "Multi-rad. Moran", PALETTE["comp"]),
    ]

    fig = plt.figure(figsize=(7.6, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)

    # Panel A: False Positive Control across Null, Mean Shift (0.5, 1.25), Composition Shift (SD=0, 0.05)
    ax_a = fig.add_subplot(gs[0, :])
    conds = [
        ("Strict null\n(all 12 genes)", "strict_null", None, None, ["nominal_call_rate"]),
        ("NB mean shift\n(eff=0.5)", "pure_mean_shift", 0.5, None, ["nominal_call_rate"]),
        ("NB mean shift\n(eff=1.25)", "pure_mean_shift", 1.25, None, ["nominal_call_rate"]),
        ("Composition\n(SD=0%)", "pure_composition_shift", 1.25, 0.0, ["nominal_call_rate"]),
        ("Composition\n(SD=5%)", "pure_composition_shift", 1.25, 0.05, ["nominal_call_rate"]),
    ]
    xc = np.arange(len(conds))
    w = 0.15
    for idx, (mkey, lbl, col) in enumerate(method_specs):
        vals = [_get(sc, mkey, mks, eff, ns) * 100.0 for _, sc, eff, ns, mks in conds]
        ax_a.bar(xc + (idx - 2) * w, vals, width=w, color=col, label=lbl, edgecolor="white", lw=0.4)
    ax_a.axhline(5.0, color="#111827", ls="--", lw=0.9, label="Nominal 5%")
    ax_a.set_xticks(xc)
    ax_a.set_xticklabels([c[0] for c in conds], fontsize=6.8)
    ax_a.set_ylabel("Nominal call rate at p ≤ 0.05 (%)")
    ax_a.set_ylim(0, 122)
    ax_a.set_title("a   False architecture control across null, NB mean shift, and composition shift (10v10)", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper right", ncol=3, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # Panel B: Micro-scale Aggregation Power vs. Scale Localization (eff=0.5)
    ax_b = fig.add_subplot(gs[1, 0])
    xm = np.arange(len(method_specs))
    tprs = [_get("micro_scale_aggregation", mk, ["tpr"], 0.5) * 100.0 for mk, _, _ in method_specs]
    locs = [_get("micro_scale_aggregation", mk, ["fine_localization"], 0.5) * 100.0 for mk, _, _ in method_specs]
    ax_b.bar(xm - 0.18, tprs, width=0.34, color=[c for _, _, c in method_specs], label="BH TPR (%)")
    ax_b.bar(xm + 0.18, locs, width=0.34, color=[c for _, _, c in method_specs], alpha=0.35, edgecolor="#111827", lw=0.6, hatch="//", label="40 µm loc. acc. (%)")
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels([lbl for _, lbl, _ in method_specs], rotation=22, ha="right", fontsize=6.4)
    ax_b.set_ylabel("Percentage (%)")
    ax_b.set_ylim(0, 122)
    ax_b.set_title("b   Micro-scale aggregation (NB, eff=0.5)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # Panel C: AUROC vs. AUPRC comparison
    ax_c = fig.add_subplot(gs[1, 1])
    aurocs = [_get("micro_scale_aggregation", mk, ["auroc"], 0.5) for mk, _, _ in method_specs]
    auprcs = [_get("micro_scale_aggregation", mk, ["auprc"], 0.5) for mk, _, _ in method_specs]
    ax_c.bar(xm - 0.18, aurocs, width=0.34, color=[c for _, _, c in method_specs], label="AUROC")
    ax_c.bar(xm + 0.18, auprcs, width=0.34, color=[c for _, _, c in method_specs], alpha=0.35, edgecolor="#111827", lw=0.6, hatch="..", label="AUPRC")
    ax_c.axhline(0.5, color="#94A3B8", ls=":", lw=0.8)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels([lbl for _, lbl, _ in method_specs], rotation=22, ha="right", fontsize=6.4)
    ax_c.set_ylabel("Ranking performance")
    ax_c.set_ylim(0.4, 1.12)
    ax_c.set_title("c   Micro-scale discrimination (NB, eff=0.5)", loc="left", fontsize=8.3)
    ax_c.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    save_figure(fig, str(OUT_DIR / "figs1_nugget_debiasing"))
    plt.close(fig)
    print("FIGS1_SAVED:", OUT_DIR / "figs1_nugget_debiasing.png")


if __name__ == "__main__":
    main()
