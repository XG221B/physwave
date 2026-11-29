"""Matched count simulations, normalization sensitivity and measured single-slide runtimes."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


def main():
    apply_pub_style()
    sim = load("v2_despace2_full_ablation")["summary"]
    norm = load("v2_normalization_ablation")["results"]
    real = load("v2_r_sota_benchmark")["ad_gse220442"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9))
    fig.subplots_adjust(left=.10, right=.97, bottom=.13, top=.92, wspace=.37, hspace=.59)
    a, b, c, d = axes.ravel()
    methods = [("physwave", "PhysWave", "physwave"), ("despace4", "DESpace2 · 4 domains", "comp"),
               ("despace16", "DESpace2 · 16 domains", "adj")]
    controls = [("strict_null", "Strict null"), ("pure_mean_shift", "Mean shift"),
                ("pure_composition_shift", "Composition\nshift")]
    signals = [("micro_scale_aggregation", "Fine-scale\naggregation"),
               ("macro_to_boundary_redistribution", "Boundary\nredistribution"),
               ("domain_interaction_control", "Domain mean\ninteraction")]
    for ax, scenarios, metric, models in [(a, controls, "nominal", methods[:2]), (b, signals, "bh", methods)]:
        offsets = np.linspace(-.22, .22, len(models))
        for (key, label, color), shift in zip(models, offsets):
            stats = [sim[scenario][key][metric] for scenario, _ in scenarios]
            ax.errorbar(np.arange(3)+shift, [100*r["mean"] for r in stats], yerr=[100*r["mc_se"] for r in stats],
                        fmt="o", ms=4.5, capsize=2, lw=.9, color=PALETTE[color], label=label)
        ax.set_xticks(np.arange(3), [label for _,label in scenarios], fontsize=7)
        ax.set_xlim(-.5,2.5)
    a.axhline(5, ls="--", color=PALETTE["neutral"], lw=.7)
    a.set(ylabel="Nominal calls, p ≤ 0.05 (%)", ylim=(0,min(105, max(10, a.get_ylim()[1]*1.45))))
    a.legend(loc="upper left", fontsize=6.5)
    a.set_title("a   Null and nuisance scenarios", loc="left")
    b.set(ylabel="Planted genes detected by BH (%)", ylim=(-5, 110))
    b.legend(loc="center left", bbox_to_anchor=(.0,.68), fontsize=6.3)
    b.set_title("b   Spatial alternatives", loc="left")

    pipelines = [("known_exposure_linear", "Known\nlinear"), ("measured_cp10k_linear", "CP10K"),
                 ("measured_log1p_cp10k", "Log1p\nCP10K"), ("measured_anscombe_vst", "VST"),
                 ("measured_log1p_raw_E_adj", "Log1p\nraw E")]
    for sc, channel, metric, label, col, marker in [
            ("pure_mean_shift","energy","nominal_call_rate","Mean shift · nominal","case","o"),
            ("micro_scale_aggregation","energy","tpr","Fine scale · BH","physwave","s"),
            ("macro_to_boundary_redistribution","biological","tpr","Boundary · BH","boundary","^")]:
        lookup = {r["method"]:r["metrics"][metric] for r in norm if r["scenario"]==sc and
                  r["channel"]==channel and r["proportion_noise_sd"]==0}
        c.plot(np.arange(len(pipelines)), [100*lookup[k] for k,_ in pipelines], lw=1.1, ms=4,
               marker=marker, color=PALETTE[col], label=label)
    c.set_xticks(range(len(pipelines)), [name for _,name in pipelines], fontsize=6.5)
    c.set(ylabel="Call or detection rate (%)", ylim=(0, 85))
    c.legend(loc="upper left", fontsize=6.2)
    c.set_title("c   Normalization ablation", loc="left")

    for idx, (key, color) in enumerate([("physwave_single_section","physwave"), ("nnSVG_single_section","case")]):
        times = np.asarray(real[key]["repetitions_seconds"], dtype=float)
        if not np.isfinite(times).all() or np.any(times <= 0):
            raise ValueError(f"Expected finite, positive wall times for {key}")
        d.scatter(idx + np.array([-.05,0,.05]), times, edgecolor=PALETTE[color],
                  facecolors="white", s=17, linewidth=.9, zorder=3)
        d.hlines(np.median(times), idx-.2, idx+.2, color=PALETTE[color], lw=1.8)
    d.set_xlim(-.55,1.55)
    d.set_yscale("log")
    times_all = [s for key in ("physwave_single_section", "nnSVG_single_section")
                 for s in real[key]["repetitions_seconds"]]
    lo, hi = min(times_all)*.8, max(times_all)*1.25
    ticks = [base*10.**k for k in range(-2, 5) for base in (1, 2, 5) if lo <= base*10.**k <= hi]
    d.set_ylim(lo, hi)
    d.set_yticks(ticks, [f"{v:g}" for v in ticks])
    d.yaxis.set_minor_formatter(NullFormatter())
    d.set_xticks([0,1], ["PhysWave\n3 band energies", "nnSVG\nsingle-slide SVG fit"])
    d.set_ylabel("Single-thread wall time (s, log scale)")
    d.set_title("d   Same slide and 50 genes", loc="left")
    save_figure(fig, str(ROOT / "figures/figs2_v2_benchmarks"))
    plt.close(fig)


if __name__ == "__main__":
    main()
