"""Paired negative-binomial endpoint ablation on the Phase 2 simulation grid."""
import os
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

import physwave as pw
from _sim_comparators import (
    MORAN, NGENES, PB, PITCH, RADII, SCENARIOS, WAVES, assignments, geometry,
    moran, patients, randomize, simulate,
)
from run_sim_benchmark import ALPHA, EFFECTS, SEED, assay_fields, streams

ARM = 10
REPS = 200
RAW = "PhysWave_raw_E_adj"
EXCESS = "PhysWave_excess"
RATIO = "PhysWave_excess_ratio"
Z = "PhysWave_Z_pi"
LOG = "PhysWave_log1p_excess"
METHODS = (RAW, EXCESS, RATIO, Z, LOG, MORAN, PB)
CASES = (("strict_null", 0.), (SCENARIOS[0], .5), (SCENARIOS[0], 1.25),
         (SCENARIOS[1], 1.25), (SCENARIOS[2], .5))
OUT = Path(__file__).resolve().parents[1] / "results" / "sim_nb_excess_ablation.json"


@lru_cache(1)
def dense_filters():
    mesh, _, _, bank, _, _ = geometry()
    filters = pw.apply_bank(bank, np.eye(len(mesh.areas)))
    return [(f, f.T @ f) for f in filters]


def filtered(f, values):
    return (f @ values.reshape(len(values), -1)).reshape(values.shape)


def permutation_moments(centered, trace, frob2, diag2):
    """Batched finite-population moments for B with zero row sums (n >= 4)."""
    n = len(centered)
    squares = centered**2
    s2 = squares.sum(0)
    s4 = np.einsum("nsg,nsg->sg", squares, squares)
    mean = s2 * trace[:, None] / (n - 1)
    pairs = n * (n - 1)
    a, b = s4 / n, -s4 / pairs
    c = (s2**2 - s4) / pairs
    d = (2*s4 - s2**2) / (pairs * (n - 2))
    e = (3*s2**2 - 6*s4) / (pairs * (n - 2) * (n - 3))
    variance = ((trace**2 + 2*frob2)[:, None] * (c - 2*d + e)
                + diag2[:, None] * (a - 4*b - 3*c + 12*d - 6*e) - mean**2)
    if not np.all((variance > 0) & (mean > 0)):
        raise ArithmeticError("Undefined permutation normalization")
    return mean, variance


def section_scores(y, mix, verify):
    field = y - y.mean(0)
    log_field = np.log1p(y)
    log_field -= log_field.mean(0)
    design = mix - mix.mean(0)
    _, _, _, bank, neighbors, _ = geometry()
    bands = defaultdict(list)
    references = []
    for band, (f, total), weights in zip(bank, dense_filters(), neighbors):
        c = f @ design
        norms = np.linalg.norm(c, axis=0)
        u = c / norms
        # B_adj = F'F - vv', v = F'u for each section's fitted mixture.
        v = f.T @ u
        diag = total.diagonal()[:, None] - v*v
        trace = diag.sum(0)
        frob2 = (np.sum(total**2) - 2*np.sum(v * (total @ v), axis=0)
                 + np.sum(v*v, axis=0)**2)
        diag2 = np.sum(diag**2, axis=0)
        for values, is_log in ((field, False), (log_field, True)):
            fv = filtered(f, values)
            projection = np.einsum("ns,nsg->sg", u, fv)
            residual = fv - u[:, :, None] * projection
            q = np.einsum("nsg,nsg->sg", residual, residual)
            mean, variance = permutation_moments(values, trace, frob2, diag2)
            excess = q - mean
            if verify:
                for s, g in ((0, 0), (len(mix.T)-1, NGENES-1)):
                    fractions = np.column_stack((mix[:, s], 1-mix[:, s]))
                    form = pw.QuadraticForm(pw.composition_basis(band, fractions))
                    ref = pw.global_permutation(values[:, s, g], form)
                    np.testing.assert_allclose(
                        [q[s, g], mean[s, g], variance[s, g]],
                        [ref.observed, ref.mean, ref.variance], rtol=2e-10, atol=1e-12)
            if is_log:
                bands[LOG].append(excess)
            else:
                bands[RAW].append(q)
                bands[EXCESS].append(excess)
                bands[RATIO].append(excess / mean)
                bands[Z].append(excess / np.sqrt(variance))
                beta = projection / norms[:, None]
                bands[MORAN].append(moran(field - design[:, :, None]*beta, weights))
                references.append(mean)
    scores = {method: np.stack(items, axis=-1) for method, items in bands.items()}
    scores[PB] = y.mean(0)[..., None]
    return scores, np.stack(references, axis=-1)


def cohort(task):
    scenario, effect, rep = task
    keys = ((1, ARM, rep) if scenario == "strict_null" else
            (2, ARM, SCENARIOS.index(scenario), EFFECTS.index(effect), rep))
    field, nb, poisson, exposure, noise, labels, _ = streams(*keys)
    rate, mix, kinds = simulate(field, ARM, scenario, effect)
    assays = assay_fields(rate, nb, poisson, exposure, False)
    _, y, _ = next(row for row in assays if row[0] == "nb_count")
    perturb = noise.normal(size=mix.shape)
    plan = assignments(2*ARM, labels)
    target = kinds == scenario
    rows = []
    for sd in ((0., .05) if scenario == SCENARIOS[1] else (0.,)):
        measured = np.clip(mix + sd*perturb, 0., 1.)
        sections, mean = section_scores(y, measured, verify=rep == 0)
        for method in METHODS:
            values = patients(sections[method])
            if not np.isfinite(values).all():
                raise ArithmeticError(f"Nonfinite {method} endpoint")
            p, contrast = randomize(values, plan)
            reject = pw.adjust_pvalues(p) <= ALPHA
            metrics = dict(target_nominal_call_rate=np.mean(p[target] <= ALPHA),
                           target_bh_call_rate=reject[target].mean())
            if scenario == "strict_null":
                metrics["sentinel_type_i"] = float(p[0] <= ALPHA)
            if scenario == SCENARIOS[2]:
                metrics.update(tpr_at_bh_005=reject[target].mean(),
                               actual_bh_fdr=np.sum(reject & ~target) / max(1, reject.sum()),
                               auroc=roc_auc_score(target, -p),
                               auprc=average_precision_score(target, -p))
                if method != PB:
                    fine, coarse = np.abs(contrast[target]).T
                    metrics["fine_localization_accuracy"] = np.mean(
                        (fine > coarse) + .5*(fine == coarse))
            if method == RAW and scenario == SCENARIOS[0]:
                for label, array in (("q", values), ("mu_pi", patients(mean))):
                    delta = (array[ARM:, target].mean((0, 1))
                             - array[:ARM, target].mean((0, 1)))
                    for wavelength, value in zip(WAVES, delta):
                        metrics[f"case_minus_control_{label}_{wavelength:g}um"] = value
            rows.append(((scenario, effect, sd, method), metrics))
    return rows


def main():
    start = time.perf_counter()
    tasks = [(s, e, i) for s, e in CASES for i in range(REPS)]
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1)) as pool:
        for rows in pool.map(cohort, tasks, chunksize=4):
            for key, metrics in rows:
                groups[key].append(metrics)
    results = []
    assert len(groups) == 6 * len(METHODS)
    for (scenario, effect, sd, method), metrics in groups.items():
        assert len(metrics) == REPS
        columns = {key: [m[key] for m in metrics] for key in metrics[0]}
        row = dict(scenario=scenario, effect=effect, proportion_noise_sd=sd, method=method,
                   metrics={k: np.mean(v) for k, v in columns.items()},
                   monte_carlo_se={k: np.std(v, ddof=1)/np.sqrt(REPS) for k, v in columns.items()})
        if scenario == "strict_null":
            hits = int(sum(columns["sentinel_type_i"]))
            row.update(sentinel_rejections=hits, sentinel_wilson95=list(
                binomtest(hits, REPS).proportion_ci(method="wilson")))
        results.append(row)
    payload = dict(seed=SEED, seed_scheme="Phase 2 streams: [seed,1,arm,rep] null; "
                   "[seed,2,arm,scenario_index,effect_index,rep] alternatives.",
                   independent_cohorts_per_cell=REPS, unique_cohorts=len(tasks),
                   patients_per_arm=ARM, sections_per_patient=2, grid_shape=[12, 12],
                   pitch_um=PITCH, wavelengths_um=list(WAVES), moran_radii_um=list(RADII),
                   genes_per_cohort=NGENES, affected_genes_per_alternative=NGENES//3,
                   assay="Gamma-Poisson counts, NB size 30, site/section exposure "
                   "20*LogNormal(0,0.15); y=count/exposure.",
                   formulas={RAW: "Q=y'B_adj y", EXCESS: "Q-mu_pi", RATIO: "Q/mu_pi-1",
                             Z: "(Q-mu_pi)/sigma_pi", LOG: "Q(log1p(y))-mu_pi(log1p(y))",
                             MORAN: "Phase 2 band-adjusted disk Moran I", PB: "Section mean of y"},
                   permutation_reference="Exact global site-permutation moments of the observed "
                   "section/gene values holding measured composition and B_adj fixed. S2 includes "
                   "all centered variation, including composition. Log endpoint uses the known "
                   "exposure rate in simulation units (scale=1).",
                   pairing="All methods share counts and 1999 balanced patient-label draws (+1). "
                   "Both composition SDs share cohorts and error draws, clipped to [0,1].",
                   inference="Section scores are averaged within patient. Two-sided max-|t| "
                   "across bands/radii. Nominal p<=0.05, BH within 12 genes. Strict null uses "
                   "g000 as sentinel; target_nominal_call_rate also averages all null genes. "
                   "Alternative rates average four affected genes then cohorts. MeanDE calls "
                   "measure mean differences. FDR is mean V/max(R,1). AUROC and average "
                   "precision use -p. Localization uses both bands and all affected genes "
                   "with half credit for ties; undefined for pseudobulk.",
                   verification="Replicate 0 in each cell checked against physwave.global_permutation "
                   "for both bands, both transforms, and two section/gene pairs.",
                   results=results)
    encoded = json.dumps(payload, indent=2, allow_nan=False)
    OUT.write_text(encoded + "\n", encoding="utf-8")
    assert json.loads(OUT.read_text(encoding="utf-8")) == payload
    print(f"Verified {len(results)} summaries in {time.perf_counter()-start:.1f} s.")


if __name__ == "__main__":
    main()
