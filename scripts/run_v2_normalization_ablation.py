"""Paired measured-library NB ablation. Run with the project Python from any directory.

Only the first 12 genes enter inference. The other 188 independently sampled
background genes contribute counts to each site's library and share its exposure.
Equal-rate background genes are summed exactly by Gamma-Poisson additivity.
"""
import os
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.signal import fftconvolve
from scipy.stats import nbinom

from _sim_comparators import NGENES, PITCH, SCENARIOS, WAVES, assignments, patients, simulate
from run_nugget_debias_ablation import ARM, NUG, RAW, REPS, metrics, operators, score_sections
from run_sim_benchmark import EFFECTS, SEED, assay_fields, streams

OUT = Path(__file__).resolve().parents[1] / "results" / "v2_normalization_ablation.json"
CASES = (("strict_null", 0.), *zip(SCENARIOS, (1.25, 1.25, .5, .5)))
BACKGROUND = ((80, .5), (64, 1.5), (32, 4.), (12, 10.))
METHODS = ("known_exposure_linear", "measured_cp10k_linear", "measured_log1p_cp10k",
           "measured_anscombe_vst", "measured_log1p_raw_E_adj")
SIZE = 30.


def transforms(cp):
    return cp, np.log1p(cp), 2 * np.sqrt(cp + 3 / 8)


def background_counts(exposure, rng):
    total = np.zeros(exposure.shape, dtype=np.int64)
    for number, rate in BACKGROUND:
        total += rng.poisson(rng.gamma(SIZE * number, exposure * rate / SIZE))
    return total


@lru_cache(4096)
def nb_quadrature(grid_index):
    """16-node Gaussian quadrature for NB(size, mean), via the Meixner recurrence."""
    mean = grid_index / 4
    theta = mean / SIZE
    j = np.arange(16)
    nodes, vectors = eigh_tridiagonal(mean + (1 + 2 * theta) * j,
                                      np.sqrt(j[1:] * (SIZE + j[1:] - 1) * theta * (1 + theta)))
    return nodes, vectors[0] ** 2


def nb_nodes(mu):
    # Interpolate nodes and weights between adjacent means (grid spacing 0.25 counts).
    lower = np.floor(4 * mu).astype(int)
    grid = np.arange(lower.min(), lower.max() + 2)
    nodes, weights = np.moveaxis(np.asarray([nb_quadrature(int(i)) for i in grid]), 1, 0)
    i = lower - grid[0]
    frac = (4 * mu - lower)[..., None]
    return tuple(v[i] + frac * (v[i + 1] - v[i]) for v in (nodes, weights))


def cumulants(mean, size):
    theta = mean / size
    var = mean * (1 + theta)
    return mean, var, var * (1 + 2 * theta), var * (1 + 6 * theta * (1 + theta))


def conditional_variances(rate, exposure, target):
    """Integrate over numerator and independent rest-of-library, conditional on rates/exposure."""
    means = exposure[..., None] * rate
    target_cum = cumulants(means, SIZE)
    bg_cum = [cumulants(exposure * n * r, SIZE * n) for n, r in BACKGROUND]
    rest = [v.sum(-1, keepdims=True) - v[..., target] +
            sum(bg[i] for bg in bg_cum)[..., None] for i, v in enumerate(target_cum)]
    mean, var, k3, k4 = rest
    sd = np.sqrt(var)
    skew = k3 / sd ** 3
    # Three nodes around the mean, matching the first four central moments of the sum.
    product = 3 + k4 / var ** 2 - skew ** 2
    left = (np.sqrt(skew ** 2 + 4 * product) - skew) / 2
    right = left + skew
    wl, wr = 1 / (left * (left + right)), 1 / (right * (left + right))
    mu = means[..., target]
    x, wx = nb_nodes(mu)
    centers = transforms(1e4 * mu / (mu + mean))
    first = np.zeros((3, *mu.shape))
    second = np.zeros_like(first)
    for other, prob in ((mean - sd * left, wl), (mean, 1 - wl - wr), (mean + sd * right, wr)):
        cp = 1e4 * x / (x + other[..., None])
        for i, values in enumerate(transforms(cp)):
            delta = values - centers[i][..., None]
            w = prob[..., None] * wx
            first[i] += (w * delta).sum(-1)
            second[i] += (w * delta ** 2).sum(-1)
    return (target_cum[1][..., target] / exposure[..., None] ** 2, *(second - first ** 2))


def exact_site_variance(rate, exposure, gene):
    """Independent PMF-convolution check of measured-scale quadrature at selected sites."""
    def pmf(mean, size):
        p = size / (size + mean)
        x = np.arange(int(nbinom.isf(1e-14, size, p)) + 1)
        mass = nbinom.pmf(x, size, p)
        return mass / mass.sum()

    other = np.ones(1)
    components = [(SIZE, r) for i, r in enumerate(rate) if i != gene]
    components += [(n * SIZE, n * r) for n, r in BACKGROUND]
    for size, r in components:
        other = fftconvolve(other, pmf(exposure * r, size))
    other = np.maximum(other, 0)
    rest = np.flatnonzero(other > 1e-16)
    wx = pmf(exposure * rate[gene], SIZE)
    x = np.arange(len(wx))[:, None]
    weights = wx[:, None] * other[rest] / other[rest].sum()
    cp = 1e4 * x / np.maximum(1, x + rest)
    return np.array([np.sum(weights * (v - np.sum(weights * v)) ** 2) for v in transforms(cp)])


def bias_diagnostics(rate, exposure, mix, target, rep):
    variances = conditional_variances(rate, exposure, target)
    accuracy = []
    if rep % 20 == 0:
        # Check the extremes of target count means on both arms, including low-count sites.
        target_ids = np.flatnonzero(target)
        mu = rate[..., target] * exposure[..., None]
        for start in (0, 2 * ARM):
            block = mu[:, start:start + 2 * ARM]
            for idx in (np.argmin(block), np.argmax(block)):
                site, s, g = np.unravel_index(idx, block.shape)
                s += start
                ref = exact_site_variance(rate[site, s], exposure[site, s], target_ids[g])
                approx = np.array([v[site, s, g] for v in variances[1:]])
                np.testing.assert_allclose(approx, ref, rtol=2e-5, atol=1e-12)
                accuracy.append(float(np.max(np.abs(approx / ref - 1))))

    _, mats = operators()
    def diagonal(f):
        fc = f @ (mix - mix.mean(0))
        u = fc / np.linalg.norm(fc, axis=0)
        return (f * f).sum(0)[:, None] - (f.T @ u) ** 2

    nug = diagonal(mats[len(WAVES)])
    rows = []
    for wave, f in zip(WAVES, mats):
        band = diagonal(f)
        correction = nug * (band.sum(0) / nug.sum(0))
        for method, variance in zip(METHODS, (*variances, variances[2])):
            weights = band if method == METHODS[-1] else band - correction
            bias = np.einsum("ns,nsg->sg", weights, variance)
            raw = np.einsum("ns,nsg->sg", band, variance).mean()
            shift = bias[2 * ARM:].mean() - bias[:2 * ARM].mean()
            rows.append(((method, wave), dict(case_minus_control_bias=shift,
                         raw_band_noise=raw, relative_case_minus_control_bias=shift / raw,
                         relative_rms_bias=np.sqrt(np.mean(bias ** 2)) / raw)))
    return rows, accuracy


def cohort(task):
    scenario, effect, rep = task
    keys = ((1, ARM, rep) if scenario == "strict_null" else
            (2, ARM, SCENARIOS.index(scenario), EFFECTS.index(effect), rep))
    field, nb, poisson, ex, noise, labels, _ = streams(*keys)
    rate, mix, kinds = simulate(field, ARM, scenario, effect)
    target = kinds == scenario
    exposure = 20 * ex.lognormal(0, .15, mix.shape)
    counts = nb.poisson(nb.gamma(SIZE, exposure[..., None] * rate / SIZE))
    known = counts / exposure[..., None]
    if rep == 0:
        _, n0, p0, e0, *_ = streams(*keys)
        old = next(y for assay, y, _ in assay_fields(rate, n0, p0, e0, False) if assay == "nb_count")
        np.testing.assert_array_equal(known, old)
    bg_rng = np.random.default_rng(np.random.SeedSequence([SEED, *keys], spawn_key=(7,)))
    background = background_counts(exposure, bg_rng)
    lib = background + counts.sum(-1)
    if lib.min() <= 0:
        raise ArithmeticError("Zero measured library")
    y = np.concatenate((known, *transforms(1e4 * counts / lib[..., None])), axis=-1)
    plan = assignments(2 * ARM, labels)
    err = noise.normal(size=mix.shape)
    boundary = scenario == SCENARIOS[3]
    rows = []
    for sd in ((0., .05) if scenario == SCENARIOS[1] else (0.,)):
        measured = np.clip(mix + sd * err, 0., 1.)
        scores, _, _, _ = score_sections(y, measured, boundary, fixture=True, check=rep == 0)
        for method, index in zip(METHODS, (0, 1, 2, 3, 2)):
            which = RAW if method == METHODS[-1] else NUG[0]
            values = {ch: methods[which][:, index*NGENES:(index+1)*NGENES]
                      for ch, methods in scores.items()}
            for ch in (("biological", "acquisition") if boundary else ("energy",)):
                row = metrics(values[ch], target, plan, scenario)
                if boundary and ch == "biological":
                    def shift(channel):
                        v = patients(values[channel])[:, target, 0]
                        return v[ARM:].mean(0) - v[:ARM].mean(0)
                    a = shift("biological")
                    row["boundary_localization"] = np.mean((a > 0) & (a > shift("acquisition")))
                rows.append(((scenario, effect, sd, ch, method), row))
    diagnostics, accuracy = bias_diagnostics(rate, exposure, mix, target, rep) if scenario == SCENARIOS[0] else ([], [])
    quantiles = np.quantile(lib, [.05, .5, .95])
    library = dict(mean=lib.mean(), within_cohort_cv=lib.std() / lib.mean(),
                   p05=quantiles[0], median=quantiles[1], p95=quantiles[2],
                   mean_background_fraction=np.mean(background / lib))
    return rows, diagnostics, ((scenario, effect), library), accuracy


def summarize(data, labels):
    result = []
    for key, rows in data.items():
        if len(rows) != REPS:
            raise ArithmeticError(f"Incomplete simulation cell {key}")
        cols = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
        result.append(dict(zip(labels, key)) | {
            "metrics": {k: v.mean() for k, v in cols.items()},
            "monte_carlo_se": {k: v.std(ddof=1) / np.sqrt(REPS) for k, v in cols.items()}})
    return result


def paired_differences(data, reference):
    paired = defaultdict(list)
    for key, rows in data.items():
        if key[-1] == reference:
            continue
        base = data[(*key[:-1], reference)]
        for a, b in zip(rows, base, strict=True):
            paired[key].append({name: a[name] - b[name] for name in a})
    return paired


def reject_constant(value):
    raise ValueError(f"Non-RFC-8259 constant {value}")


def main():
    endpoints, biases, libraries = defaultdict(list), defaultdict(list), defaultdict(list)
    checks = []
    tasks = [(s, e, r) for s, e in CASES for r in range(REPS)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for i, (rows, diag, (key, lib), acc) in enumerate(pool.map(cohort, tasks, chunksize=2), 1):
            for group, row in rows:
                endpoints[group].append(row)
            for (method, wave), row in diag:
                biases[(wave, method)].append(row)
            libraries[key].append(lib)
            checks.extend(acc)
            if i % REPS == 0:
                print(f"{i}/{len(tasks)} cohorts", flush=True)
    assert len(endpoints) == 35 and len(biases) == 10 and len(checks) == 40
    labels = ("scenario", "effect", "proportion_noise_sd", "channel", "method")
    bias_labels = ("wavelength_um", "method")
    payload = dict(
        seed=SEED, independent_cohorts_per_condition=REPS, unique_cohorts=len(tasks),
        patients_per_arm=ARM, sections_per_patient=2, genes_tested=NGENES, alternative_targets=4,
        grid=[12, 12], pitch_um=PITCH, wavelengths_um=list(WAVES), nb_size=SIZE,
        generation="Original Phase 2 simulate(), seed keys, site exposures 20*LogNormal(0,0.15), "
                   "target Gamma-Poisson counts, proportion errors and patient-label draws. Original "
                   "assay_fields output verified bitwise for the first cohort of each condition.",
        background=dict(genes=sum(n for n, r in BACKGROUND),
                        pools=[dict(genes=n, rate_per_exposure=r) for n, r in BACKGROUND],
                        model="Constant-rate background genes, independent conditional on the same "
                              "site exposure. No group, spatial or mixture effects. Each tier's sum "
                              "is sampled exactly as NB(size=30*n, mean=n*rate*exposure) on the "
                              "eighth child of the original seed sequence. Measured library sums all "
                              "200 genes including targets. Background genes are excluded from BH."),
        pipelines=dict(zip(METHODS, ["counts/exposure", "CP10K", "log1p(CP10K)",
                                     "2*sqrt(CP10K+3/8)", "log1p(CP10K), raw"])),
        score="CP10K=10000*counts/measured_library. First four use the v0.1.0 composition-adjusted "
              "HF-nugget p=2 estimator on the transformed values. Fifth uses the same projected band "
              "energy without subtraction (projected collar contrast on boundary endpoints).",
        inference="Both serial sections averaged within patient. Same 1999 balanced patient label "
                  "draws (+1), two-sided max across 40/90 um. BH within 12 genes per endpoint. "
                  "Nominal p<=0.05: all 12 nulls or four targets. FDR=mean[V/max(R,1)]. AUROC "
                  "uses -p. Localization includes all four targets: larger absolute standardized "
                  "contrast at 40 um (half credit for ties); boundary requires a positive 40 um "
                  "biological shift larger than the matched acquisition-edge shift. Composition SD "
                  "0/0.05 uses identical counts and error draws. SEs use 200 independent cohorts.",
        bias_definition="Pure mean shift only. V=sitewise conditional variance of normalized gene "
                        "given latent rates and exposure, integrating numerator AND random rest of "
                        "library. Nodes independent conditionally. Band noise=diag(B) dot V; p=2 "
                        "subtracts (trace(B)/trace(N))*diag(N) dot V. Report target case-minus-control "
                        "noise bias in native squared units and divided by that cohort's mean raw band "
                        "noise across both arms. Relative RMS uses all target sections/genes per cohort. "
                        "Known exposure uses exact NB variance. Measured transforms use 16-node NB "
                        "quadrature for the numerator and three nodes matching four moments for the "
                        "independent rest. Numerical diagnostic only; never used in inference.",
        bias_quadrature_check=dict(sites_checked=len(checks),
                                   method="Independent discrete NB PMF convolution, extreme means "
                                          "in each arm of every twentieth mean-shift cohort.",
                                   max_relative_variance_error=max(checks)),
        library_summaries=summarize(libraries, ("scenario", "effect")),
        results=summarize(endpoints, labels), heteroscedasticity=summarize(biases, bias_labels),
        paired_reference=METHODS[1],
        paired_endpoint_differences=summarize(paired_differences(endpoints, METHODS[1]), labels),
        paired_bias_differences=summarize(paired_differences(biases, METHODS[1]), bias_labels))
    # Native-unit bias differences across distinct transforms are not comparable.
    for row in payload["paired_bias_differences"]:
        for field in ("metrics", "monte_carlo_se"):
            for name in ("case_minus_control_bias", "raw_band_noise"):
                del row[field][name]
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    json.loads(encoded, parse_constant=reject_constant)
    OUT.write_text(encoded, encoding="utf-8")
    assert json.loads(OUT.read_text(encoding="utf-8"), parse_constant=reject_constant) == payload
    print(f"Verified {OUT}", flush=True)


if __name__ == "__main__":
    main()
