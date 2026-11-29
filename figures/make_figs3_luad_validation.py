"""POSTN patient-level measurements for the lung sensitivity and follow-up cohorts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import PALETTE, apply_pub_style


ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / name).read_bytes())


def paired_lines(ax, frame, labels):
    data = frame.to_numpy() * 1000
    for row in data:
        ax.plot([0, 1], row, "o-", color="#758B95", alpha=.75, lw=.65, ms=2.4)
    ax.plot([0, 1], np.nanmean(data, axis=0), "D-", color=PALETTE["physwave"], lw=1.8, ms=4.8,
            label="Patient mean")
    ax.set(xticks=[0, 1], xticklabels=labels, xlim=(-.3, 1.3))
    ax.legend(loc="best")


def stage_points(ax, stages, ticks, colours):
    for x, (sample, tick, colour) in enumerate(zip(stages, ticks, colours)):
        values = 1000 * np.sort(sample.to_numpy(dtype=float))
        # Use fixed lateral offsets solely for visibility; the axis unit is categorical.
        offsets = np.random.default_rng(481+x).permutation(np.linspace(-.12, .12, len(values)))
        ax.scatter(x + offsets, values, color=colour, s=17, linewidth=0)
        ax.plot([x-.19, x+.19], np.repeat(values.mean(), 2), color=PALETTE["dark"], lw=1.8)
    ax.set_xticks(range(len(ticks)), [f"{s}\n(n = {len(v)})" for s, v in zip(ticks, stages)])
    ax.set_xlim(-.40, len(ticks)-.60)


def main():
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.15), layout="constrained")
    a, b, c, d = axes.ravel()
    original = read("v2_luad_validation_discovery.json")["IAC_minus_preinvasive"]["postn"]
    disk = read("v2_luad_footprint.json")["summary"]
    original_d = pd.DataFrame(original["per_patient"]).set_index("patient").contrast
    cropped_d = pd.DataFrame(disk["per_patient"]).set_index("patient").contrast
    paired_lines(a, pd.concat([original_d, cropped_d], axis=1).dropna(), ["Whole section", "3-mm disk"])
    a.set_title("a   Sampling footprint in the discovery cohort", loc="left")
    a.set_ylabel("Paired change in coarse minus fine\nband energy (10⁻³ units)")

    held = read("v2_luad_validation_disjoint.json")["IAC_minus_MIA"]["postn"]
    paired_lines(b, pd.DataFrame(held["per_patient"])[["fine", "coarse"]], ["250 µm", "1,400 µm"])
    b.set_title("b   Four additional paired patients", loc="left")
    b.set_ylabel("Invasive minus microinvasive\nband energy (10⁻³ units)")

    zhu = pd.DataFrame(read("exploratory_postn_gse189487.json")["patients"])
    stage_points(c, [zhu.loc[zhu.stage == s, "coarse_minus_fine"] for s in ("AIS", "IAC")],
                 ["In situ", "Invasive"], [PALETTE["physwave"], PALETTE["physwave"]])
    c.set_title("c   Zhu cohort, different patients", loc="left")

    japan = read("v2_luad_validation_takano.json")
    rows = [(s["patient"], s["stage"], s["energy"]["POSTN"][2] - s["energy"]["POSTN"][0])
            for s in japan["sections"] if not s["ineligible_wavelengths"]]
    values = pd.DataFrame(rows, columns=["patient", "stage", "energy"]).groupby(["stage", "patient"]).energy.mean()
    stage_points(d, [values.loc[s] for s in ("AIS", "MIA", "IAC")],
                 ["In situ\nTsukuba", "Microinvasive\nTsukuba", "Invasive\nNCC East"],
                 [PALETTE["physwave"], PALETTE["physwave"], PALETTE["case"]])
    d.set_title("d   Takano cohort, different patients", loc="left")
    for ax in (c, d):
        ax.set_ylabel("Patient coarse minus fine\nband energy (10⁻³ units)")
    lows, highs = zip(c.get_ylim(), d.get_ylim())
    for ax in (c, d):
        ax.set_ylim(min(lows), max(highs))
    for ax in axes.ravel():
        ax.axhline(0, color="#555E65", lw=.6, ls=":", zorder=-1)
    fig.savefig(ROOT / "figures/figs3_luad_validation.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
