"""Paired NB ablation of composition-adjusted spectral nugget estimators."""
import os
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial import Chebyshev
from sklearn.metrics import average_precision_score, roc_auc_score

import physwave as pw
from physwave.scales import Polynomial
from _sim_comparators import (
    MORAN, NGENES, PB, PITCH, RADII, SCENARIOS, WAVES, assignments, geometry, moran,
    patients, randomize, simulate,
)
from run_sim_benchmark import ALPHA, EFFECTS, SEED, assay_fields, streams

ARM, REPS = 10, 200
RAW, RESID = "PhysWave_raw", "PhysWave_excess_resid"
NUG = ("PhysWave_nugget_p2", "PhysWave_nugget_p4")
PHYS = (RAW, RESID, *NUG)
POWERS = (2, 4)
CASES = (("strict_null", 0.), (SCENARIOS[0], .5), (SCENARIOS[0], 1.25),
         (SCENARIOS[1], 1.25), (SCENARIOS[2], .5), (SCENARIOS[3], .5))
OUT = Path(__file__).resolve().parents[1] / "results" / "sim_nugget_debias_ablation.json"


@lru_cache(1)
def operators():
    mesh, _, _, bank, _, _ = geometry()
    base = bank[0]
    bound = base.polynomial.bound
    # x = 2 lambda / bound - 1 is the common Chebyshev coordinate.
    high = [replace(base, polynomial=Polynomial(np.nan, bound,
                    (Chebyshev([.5, .5])**p).coef, 0., 0.)) for p in POWERS]
    joint = [*bank, *high]
    assert max(b.polynomial.degree for b in joint) == max(b.polynomial.degree for b in bank)
    # Small fixed graph: compile all matrices with one shared recurrence on the identity.
    mats = pw.apply_bank(joint, np.eye(len(mesh.areas)))
    for f, p in zip(mats[len(bank):], POWERS):
        direct = np.linalg.matrix_power(mesh.L.toarray()/bound, p)*base.mass_factor.T
        np.testing.assert_allclose(f, direct, atol=2e-15, rtol=2e-13)
    return joint, mats


def score_sections(y, mix, boundary, *, variance=None, target=None, check=False, fixture=False):
    _, _, _, _, neighbors, collars = geometry()
    joint, mats = operators()
    n, sections, genes = y.shape
    field = y - y.mean(0)
    c = mix - mix.mean(0)
    def project_coefficient(design, values):
        return np.einsum("ns,nsg->sg", design, values) / np.sum(design**2, axis=0)[:, None]

    residual = field - c[..., None]*project_coefficient(c, field)
    residual_s2 = np.sum(residual**2, axis=0)/(n-1)
    channels = {"energy": np.ones(n)}
    if boundary:
        channels.update(biological=collars[0], acquisition=collars[1])
    forms = defaultdict(list)
    morans, total, nuggets, nug_diags = [], [], [], []
    for j, f in enumerate(mats):
        fc = f @ c
        norm = np.linalg.norm(fc, axis=0)
        if np.any(norm == 0):
            raise ValueError("Expected a nonconstant measured mixture in this benchmark")
        u = fc / norm
        fv = (f @ field.reshape(n, -1)).reshape(field.shape)
        projection = np.einsum("ns,nsg->sg", u, fv)
        square = (fv - u[..., None]*projection)**2
        v = f.T @ u
        if j < len(WAVES) and not fixture:
            morans.append(moran(field - c[..., None]*(projection/norm[:, None]), neighbors[j]))
        if fixture:
            total.append(np.sum(fv**2, axis=0))
        for name, w in (channels.items() if j < len(WAVES) else [("energy", channels["energy"])]):
            if name == "energy":
                diag = np.sum(f*f, axis=0)[:, None] - v*v
                q = square.sum(0)
            else:
                # diag of (F-u v')' W (F-u v') for each section.
                diag = ((w @ (f*f))[:, None] - 2*v*(f.T @ (w[:, None]*u))
                        + v*v*(w @ (u*u)))
                q = np.einsum("n,nsg->sg", w, square)
            if check:
                for s in (0, sections-1):
                    design = np.column_stack([mix[:, s], 1-mix[:, s]])
                    proj = pw.composition_basis(joint[j], design)
                    rf = proj.residual(f)
                    ref_diag = w @ (rf*rf)
                    np.testing.assert_allclose(diag[:, s], ref_diag, atol=2e-12)
                    np.testing.assert_allclose(q[s], w @ ((rf @ y[:, s])**2), atol=2e-11)
                    if j < len(WAVES):
                        form = pw.QuadraticForm(proj, "boundary", w)
                        r = y[:, s, 0] - design @ (np.linalg.pinv(design) @ y[:, s, 0])
                        ref = pw.global_permutation(r, form)
                        np.testing.assert_allclose(residual_s2[s, 0]*diag[:, s].sum(),
                                                   ref.mean, atol=2e-12)
            if j < len(WAVES):
                forms[name].append((q, diag))
            else:
                nuggets.append(q)
                nug_diags.append(diag)

    def node_sum(diagonal):
        return np.einsum("ns,nsg->sg", diagonal, variance)

    scores, audits = {}, {}
    for channel, bands in forms.items():
        by_method = defaultdict(list)
        for j, (q, diag) in enumerate(bands):
            trace = diag.sum(0)[:, None]
            by_method[RAW].append(q)
            by_method[RESID].append(q - residual_s2*trace)
            for method, qn, nd in zip(NUG, nuggets, nug_diags):
                tn = nd.sum(0)[:, None]
                if np.any(tn <= 0):
                    raise ArithmeticError("Nonpositive nugget trace")
                by_method[method].append(q - qn*(trace/tn))
                if variance is not None and channel != "acquisition":
                    # Conditional expected noise contribution under independent NB errors.
                    # The oracle weight is only a diagnostic and never enters a tested endpoint.
                    noise_m, noise_n = node_sum(diag), node_sum(nd)
                    bias = noise_m - (trace/tn)*noise_n
                    oracle = noise_m/noise_n
                    z = bias[:, target]
                    audits[channel, WAVES[j], method] = dict(
                        mean_trace=float(trace.mean()),
                        mean_noise_contribution=float(noise_m[:, target].mean()),
                        scalar_mean_bias=float(z.mean()), scalar_mean_squared_bias=float((z*z).mean()),
                        scalar_case_minus_control_bias=float(z[2*ARM:].mean()-z[:2*ARM].mean()),
                        constant_variance_max_abs_bias=float(np.max(abs(trace - (trace/tn)*tn))),
                        oracle_profile_max_abs_bias=float(np.max(abs(noise_m - oracle*noise_n))))
        scores[channel] = {m: np.stack(b, axis=-1) for m, b in by_method.items()}
    if not fixture:
        scores["energy"][MORAN] = np.stack(morans, axis=-1)
        scores["energy"][PB] = y.mean(0)[..., None]
    return scores, audits, total, nuggets


def fine_signal_diagnostic():
    """Fixed design: phase-averaged pure fine wave and iid Gaussian noise reference."""
    _, modes, comp, _, _, _ = geometry()
    _, mats = operators()
    grams = []
    for f in mats:
        fc = f @ (comp-comp.mean())
        u = fc/np.linalg.norm(fc)
        rf = f - np.outer(u, u @ f)
        grams.append(rf.T @ rf)
    # Average over the two unit-RMS quadratures used by the 40 um simulator.
    fine_modes = modes[:, :2]
    def signal(b):
        return np.mean(np.sum(fine_modes * (b @ fine_modes), axis=0))
    band = grams[0]
    result = {}
    for p, nug in zip(POWERS, grams[len(WAVES):]):
        t = np.trace(nug)
        scaled = nug*(np.trace(band)/t)
        result[str(p)] = dict(fine_signal_fraction_removed=signal(scaled)/signal(band),
                              nugget_effective_df=t*t/np.sum(nug**2),
                              debiased_to_raw_gaussian_white_noise_sd=
                              np.linalg.norm(band-scaled)/np.linalg.norm(band))
    return result


def exact_fixture():
    rng = streams(3)[0]
    _, mix, _ = simulate(rng, ARM, SCENARIOS[1], 1.25)
    beta = rng.normal(size=(2, NGENES))
    cb = mix[..., None]*beta[0] + (1-mix[..., None])*beta[1]
    y = rng.normal(size=cb.shape)
    exact, _, total, nuggets = score_sections(cb, mix, True, fixture=True)
    original, _, _, n0 = score_sections(y, mix, True, fixture=True)
    shifted, _, _, n1 = score_sections(y+cb, mix, True, fixture=True)
    ref = max(x.max() for x in total[:len(WAVES)])
    ratios, shifts = {}, {}
    for channel, methods in exact.items():
        for method, value in methods.items():
            key = f"{channel}/{method}"
            ratios[key] = np.abs(value).max()/ref
            shifts[key] = np.abs(original[channel][method]-shifted[channel][method]).max()
    for k, p in enumerate(POWERS):
        key = f"nugget_energy/p{p}"
        ratios[key] = np.max(nuggets[k])/total[len(WAVES)+k].max()
        shifts[key] = np.abs(n0[k]-n1[k]).max()
    assert max(ratios.values()) < 1e-20 and max(shifts.values()) < 1e-12
    return dict(sections=cb.shape[1], genes=NGENES, max_total_band_energy=ref,
                ratio_definition="max absolute fixture endpoint / max unadjusted band energy; "
                "standalone nugget energy uses its own unadjusted energy as denominator",
                ratios=ratios, max_abs_change_y_plus_Cbeta=shifts)


def metrics(values, target, plan, scenario):
    p, contrast = randomize(patients(values), plan)
    reject = pw.adjust_pvalues(p) <= ALPHA
    out = dict(nominal_call_rate=(p[target] <= ALPHA).mean(),
               bh_call_rate=reject[target].mean())
    if scenario == "strict_null":
        out["sentinel_fpr"] = float(p[0] <= ALPHA)
    if scenario in SCENARIOS[2:]:
        out.update(tpr=reject[target].mean(), fdr=np.sum(reject & ~target)/max(1, reject.sum()),
                   auroc=roc_auc_score(target, -p), auprc=average_precision_score(target, -p))
    if scenario == SCENARIOS[2] and values.shape[-1] == 2:
        fine, coarse = np.abs(contrast[target]).T
        out["fine_localization"] = np.mean((fine > coarse) + .5*(fine == coarse))
    return out


def cohort(task):
    scenario, effect, rep = task
    keys = ((1, ARM, rep) if scenario == "strict_null" else
            (2, ARM, SCENARIOS.index(scenario), EFFECTS.index(effect), rep))
    field, nb, poisson, exposure_rng, noise, labels, _ = streams(*keys)
    rate, mix, kinds = simulate(field, ARM, scenario, effect)
    target = kinds == scenario
    # Reproduce the harness exposure draw for conditional variance, preserving all RNG streams.
    exposure = 20*streams(*keys)[3].lognormal(0, .15, mix.shape)
    y = next(y for name, y, _ in assay_fields(rate, nb, poisson, exposure_rng, False)
             if name == "nb_count")
    variance = rate/exposure[..., None] + rate**2/30
    err = noise.normal(size=mix.shape)
    plan = assignments(2*ARM, labels)
    boundary = scenario in ("strict_null", SCENARIOS[3])
    reports, audits = [], []
    for sd in ((0., .05) if scenario == SCENARIOS[1] else (0.,)):
        scores, diagnostics, _, _ = score_sections(y, np.clip(mix+sd*err, 0, 1), boundary,
                                                   variance=variance, target=target, check=rep == 0)
        cell = (scenario, effect, sd)
        audits.extend((cell+k, v) for k, v in diagnostics.items())
        for channel in (("energy", "biological") if boundary else ("energy",)):
            for method, values in scores[channel].items():
                if not np.all(np.isfinite(values)):
                    raise ArithmeticError(f"Nonfinite {method} score")
                row = metrics(values, target, plan, scenario)
                if channel == "biological" and scenario == SCENARIOS[3]:
                    def shift(key):
                        v = patients(scores[key][method])[:, target, 0]
                        return v[ARM:].mean(0)-v[:ARM].mean(0)
                    a, b = shift(channel), shift("acquisition")
                    row["boundary_localization"] = np.mean((a > 0) & (a > b))
                reports.append((cell+(channel, method), row))
    return reports, audits


def summarize(groups, audit):
    results = []
    for key, rows in groups.items():
        if len(rows) != REPS:
            raise ArithmeticError("Incomplete simulation cell")
        labels = ["scenario", "effect", "proportion_noise_sd", "channel"]
        if audit:
            labels.append("wavelength_um")
        row = dict(zip(labels+["method"], key))
        columns = {k: np.asarray([v[k] for v in rows]) for k in rows[0]}
        row["metrics"] = {k: a.mean() for k, a in columns.items()}
        if audit:
            m = row["metrics"]
            m["scalar_rms_bias"] = np.sqrt(m.pop("scalar_mean_squared_bias"))
            for k in ("constant_variance_max_abs_bias", "oracle_profile_max_abs_bias"):
                m[k] = columns[k].max()
        else:
            row["monte_carlo_se"] = {k: a.std(ddof=1)/np.sqrt(REPS) for k, a in columns.items()}
        results.append(row)
    return results


def main():
    start = time.perf_counter()
    fixture = exact_fixture()
    reports, audits = defaultdict(list), defaultdict(list)
    tasks = [(s, e, r) for s, e in CASES for r in range(REPS)]
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1)) as pool:
        for rows, diagnostics in pool.map(cohort, tasks, chunksize=4):
            for k, row in rows:
                reports[k].append(row)
            for k, row in diagnostics:
                audits[k].append(row)
    assert len(reports) == 7*6+2*4 and len(audits) == (7+2)*2*2
    joint, _ = operators()
    payload = dict(
        seed=SEED, independent_cohorts_per_cell=REPS, unique_cohorts=len(tasks),
        n_per_arm=ARM, sections_per_patient=2, genes=NGENES, affected_genes=4,
        grid=[12, 12], pitch_um=PITCH, wavelengths_um=list(WAVES), radii_um=list(RADII),
        nb_size=30, exposure="20 * LogNormal(0,0.15) independently per site and section",
        assay="Gamma-Poisson counts / exposure. Paired original Phase 2 RNG streams. "
              "Both composition-noise SDs share counts and proportion error draws.",
        methods={RAW: "Q_adj", RESID: "Q_adj - trace(B_adj) * ||(I-CC+)y||^2/(n-1)",
                 **{m: f"Q_adj - trace(B_adj)*Q_nug_adj/trace(B_nug_adj), p={p}"
                    for m, p in zip(NUG, POWERS)}, MORAN: "Band-adjusted patient multiradius Moran",
                 PB: "Section mean of exposure-normalized counts"},
        operator=dict(bound=joint[0].polynomial.bound, degrees=[b.polynomial.degree for b in joint],
                      actual_lambda_max=np.linalg.eigvalsh(joint[0].mesh.L.toarray())[-1],
                      nugget_polynomials="(lambda / bound)^p",
                      implementation="One shared Chebyshev recurrence per identity block builds cached "
                      "dense filters. No extra Laplacian products; extra filter accumulations, dense "
                      "applications and projections still cost work."),
        inference="1999 balanced label draws (+1), patient-level average of two sections, two-sided "
                  "max across both bands/radii, then BH within 12 genes per endpoint. Nominal calls "
                  "use p<=0.05; strict-null averages all 12 genes. Alternatives average four targets. "
                  "FDR=mean V/max(R,1). AUROC and average precision use -p. Fine localization uses "
                  "larger absolute standardized contrast across all targets, half credit for ties. "
                  "Boundary localization requires positive signed 40 um biological shift exceeding "
                  "the acquisition-edge shift, all targets. PB has no localization endpoint.",
        diagnostics="Conditional independent NB rate variance V_i=rate_i/exposure_i+rate_i^2/30. "
                    "For each section/gene, noise_m=diag(B_m) dot V, noise_n likewise. Scalar "
                    "bias=noise_m-(tr_m/tr_n)*noise_n. Oracle replaces tr_m/tr_n by noise_m/noise_n "
                    "using the known relative node variance profile. Only noise bias is assessed; "
                    "this oracle is not a fitted endpoint. RMS spans target genes, sections, cohorts. "
                    "Constant variance check uses V_i=1.",
        verification="Both nugget matrices checked against direct Laplacian powers. First cohort of "
                     "each cell checked against dense projected matrices with the library composition "
                     "basis and residual permutation means at two sections. Fixture checks include "
                     "both collars, random y+C beta, and standalone nugget energies.",
        fine_mode_diagnostic=fine_signal_diagnostic(), exact_fixture=fixture,
        results=summarize(reports, False),
        heteroscedasticity=summarize(audits, True))
    encoded = json.dumps(payload, indent=2, allow_nan=False)
    OUT.write_text(encoded+"\n", encoding="utf-8")
    assert json.loads(OUT.read_text(encoding="utf-8")) == payload
    print(f"Verified {len(reports)} endpoint and {len(audits)} noise summaries "
          f"in {time.perf_counter()-start:.1f} s.")


if __name__ == "__main__":
    main()
