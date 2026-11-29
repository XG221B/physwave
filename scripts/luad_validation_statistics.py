"""Patient-level summaries for the prespecified POSTN and 12-gene lung follow-up."""
from itertools import combinations, islice

import numpy as np
from scipy.stats import false_discovery_control, spearmanr

from physwave.paired import paired_sign_flip_test


WAVES = (250, 600, 1400)
BOOTSTRAPS = 10_000
SEED = 20261129


def gene_effects(differences, genes):
    return {g: dict(zip(map(str, WAVES), map(float, row))) for g, row in zip(genes, differences)}


def postn_summary(bands, resampled):
    """Bands contain later minus earlier stage. Bootstrap resamples whole patients."""
    return {"stage_difference_250": float(bands[0]), "stage_difference_1400": float(bands[2]),
            "coarse_minus_fine": float(bands[2] - bands[0]),
            "bootstrap95": np.quantile(resampled[:, 2] - resampled[:, 0], [.025, .975]).tolist()}


def patient_stages(rows, names):
    """Average repeat sections equally after checking common physical support."""
    groups = {}
    for row in rows:
        if row["ineligible_wavelengths"]:
            continue
        key = (row["patient"], row["stage"])
        groups.setdefault(key, []).append(row)
    patients = {}
    for key, sections in sorted(groups.items()):
        fields = np.array([[row["energy"][g] for g in names] for row in sections])
        patients[key] = {"energy": fields.mean(axis=0),
                         "area": float(np.mean([row["area_mm2"] for row in sections])),
                         "centre": sections[0]["centre"], "sections": len(sections)}
        if any(row["centre"] != patients[key]["centre"] for row in sections):
            raise ValueError(f"Inconsistent collection centre for {key}")
        if "postn_without_targets" in sections[0]:
            patients[key]["without_targets"] = np.mean([r["postn_without_targets"] for r in sections], axis=0)
    return patients


def paired(patients, names, before, after):
    earlier = {p for p, s in patients if s == before}
    later = {p for p, s in patients if s == after}
    donors = sorted(earlier & later)
    a = [patients[p, before] for p in donors]
    b = [patients[p, after] for p in donors]
    if len(donors) < 2 or any(lo["centre"] != hi["centre"] for lo, hi in zip(a, b)):
        raise ValueError("At least two complete same-centre patient pairs are required")
    y = np.array([hi["energy"] - lo["energy"] for lo, hi in zip(a, b)])
    gene = names.index("POSTN")
    z = y[:, gene, :]
    d = z[:, 2] - z[:, 0]
    n = len(d)
    idx = np.random.default_rng(SEED).integers(n, size=(BOOTSTRAPS, n))
    data = postn_summary(z.mean(0), z[idx].mean(1))
    loo = (d.sum() - d) / (n - 1)
    data.update(n=n, positive=int((d > 0).sum()), negative=int((d < 0).sum()),
                leave_one_out_range=[float(loo.min()), float(loo.max())],
                exact_p=float(paired_sign_flip_test(d[:, None, None])["p_omnibus"][0]))
    centres = np.array([row["centre"] for row in b])
    area_ratio = np.log([hi["area"] / lo["area"] for lo, hi in zip(a, b)])
    data["by_centre"] = {c: {"patients": int((centres == c).sum()),
                             "mean": float(d[centres == c].mean())} for c in sorted(set(centres))}
    data["area_log_ratio_spearman"] = (float(spearmanr(area_ratio, d).statistic)
                                       if np.ptp(area_ratio) and np.ptp(d) else None)
    data["per_patient"] = [{"patient": p, "centre": str(centres[i]), "log_area_ratio": float(area_ratio[i]),
                            "fine": float(z[i, 0]), "coarse": float(z[i, 2]), "contrast": float(d[i])}
                           for i, p in enumerate(donors)]
    if "without_targets" in a[0]:
        other = np.array([hi["without_targets"] - lo["without_targets"] for lo, hi in zip(a, b)])
        off = other[:, 2] - other[:, 0]
        data["targets_omitted_from_nmf"] = dict(postn_summary(other.mean(0), other[idx].mean(1)),
                                                positive=int((off > 0).sum()))
    return {"postn": data, "mean_by_gene": gene_effects(y.mean(0), names),
            "unpaired_or_ineligible_patients": sorted((earlier | later) - set(donors))}, donors, y


def exact_unpaired(early, late, postn, other):
    """One common label allocation across all wavelengths and genes.

    Divide each gene-band by its label-invariant SD before maximizing over bands.
    The single POSTN contrast is tested in its original units.
    """
    data = np.concatenate([early, late])
    n0, n = len(early), len(data)
    cube = data[:, other, :]
    centre = cube - cube.mean(axis=0)
    sd = cube.std(axis=0, ddof=1)
    std = np.divide(centre, sd, out=np.zeros_like(centre), where=sd > 0)
    d = data[:, postn, 2] - data[:, postn, 0]
    features = np.column_stack([d, std.reshape(n, -1)])
    totals = features.sum(axis=0)

    def scores(sums):
        diffs = np.abs((totals - sums) / (n - n0) - sums / n0)
        omni = diffs[:, 1:].reshape(-1, len(other), len(WAVES)).max(axis=2)
        return np.column_stack([diffs[:, 0], omni])

    observed = scores(features[:n0].sum(0)[None])[0]
    # Round-off bound scales with the actual profile (including near-zero values).
    scale = np.abs(features).max(axis=0)
    tolerance = 64 * n * np.finfo(float).eps * np.r_[scale[0], scale[1:].reshape(-1, 3).max(1)]
    counts = np.zeros_like(observed, dtype=int)
    allocations = 0
    choices = combinations(range(n), n0)
    while block := list(islice(choices, 1024)):
        sums = features[np.asarray(block)].sum(axis=1)
        counts += (scores(sums) >= observed - tolerance).sum(axis=0)
        allocations += len(block)
    return counts / allocations, allocations


def unpaired(patients, names, before, after, *, same_centre):
    left = {p for p, stage in patients if stage == before}
    right = {p for p, stage in patients if stage == after}
    if min(len(left), len(right)) < 2 or left & right:
        raise ValueError("Unpaired contrasts require two disjoint groups with at least two patients each")
    a = [v for (p, stage), v in patients.items() if stage == before]
    b = [v for (p, stage), v in patients.items() if stage == after]
    centres_a = {v["centre"] for v in a}
    centres_b = {v["centre"] for v in b}
    if (same_centre and len(centres_a | centres_b) != 1) or (not same_centre and centres_a & centres_b):
        raise ValueError("Unexpected overlap between stage and study centre")
    early, late = np.array([v["energy"] for v in a]), np.array([v["energy"] for v in b])
    effect = late.mean(0) - early.mean(0)
    g = names.index("POSTN")
    rng = np.random.default_rng(SEED)
    ia = rng.integers(len(a), size=(BOOTSTRAPS, len(a)))
    ib = rng.integers(len(b), size=(BOOTSTRAPS, len(b)))
    boot = late[ib, g].mean(1) - early[ia, g].mean(1)
    out = {"n": {before: len(a), after: len(b)}, "postn": postn_summary(effect[g], boot),
           "mean_by_gene": gene_effects(effect, names),
           "stage_means_postn": {before: early[:, g].mean(0).tolist(), after: late[:, g].mean(0).tolist()}}
    if same_centre:
        other = [i for i in range(len(names)) if i != g]
        p, allocations = exact_unpaired(early, late, g, other)
        q = false_discovery_control(p[1:])
        out["postn"]["exact_p"] = float(p[0])
        out["allocations"] = allocations
        out["omnibus_family"] = {names[idx]: {"p": float(v), "q": float(adj)}
                                 for idx, v, adj in zip(other, p[1:], q)}
    else:
        out["interpretation"] = "Descriptive centre-and-stage contrast. A separate stage effect is unidentifiable."
    return out
