"""Reproduce the full GSE348499 Xenium analysis from individual raw-count H5ADs.

Run with the project interpreter. Counts CSV rows are patients (transpose for R).
The Phase 3 panel, tiling, NMF, marker signatures, and PhysWave implementation are shared.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import run_phase3_multiplatform as phase
import anndata as ad
import numpy as np
import pandas as pd
import psutil
from scipy import sparse, special, stats
from threadpoolctl import threadpool_limits

pw = phase.pw
ROOT = phase.ROOT
SEED = phase.SEED
WAVES = [150, 400, 1000]
DRAWS = 1999
PREFIX = "v2_xenium_full44"


def peak_memory():
    peak = psutil.Process().memory_info().peak_wset
    if peak >= 2**31:
        raise MemoryError(f"Peak working set {peak:,} bytes exceeds budget")
    return peak


def extract_slide(path, info, common, run_genes):
    xy, counts, sizes, lib, _, diag, regions = phase.tile(
        path, common, common, 50., [], epithelial_interface=True)
    pb = counts.sum(0, dtype=np.int64)
    assert pb.sum() == lib.sum() and (counts.sum(1) == lib).all()
    assert sizes.sum() + diag["cells_on_zero_library_tiles"] == info["cells"]
    comp, nmf_diag = phase.nmf_proxy(counts, lib, 6)
    marker = phase.marker_design(counts, lib, common)
    # Convert bounded gene blocks to CSC to avoid dense copies of the entire tile panel.
    chosen = pd.Index(common).get_indexer(run_genes)
    matrix = sparse.hstack([sparse.csc_matrix(counts[:, ids]) for ids in np.array_split(chosen, 32)], format="csc")
    del counts
    obs = pd.DataFrame(dict(patient_id=info["patient_id"], section_id=info["section_id"],
                            group=int(info["condition"] == "pCR"), exposure=lib/1e4),
                       index=np.arange(len(lib)).astype(str))
    sample = ad.AnnData(matrix, obs=obs, var=pd.DataFrame(index=run_genes),
                        obsm=dict(spatial=xy, composition=comp), uns=dict(spatial_unit="um", pitch=50.))
    endpoints = []
    for proxy in (comp, marker):
        sample.obsm["composition"] = proxy
        frame = pw.analyze_section(sample, WAVES, counts=True, reference="none", block_size=32,
                                   nugget_power=2, collar=regions[0], interior=regions[1],
                                   boundary_reference=False, trace_options=dict(mode="auto", probes=96, seed=SEED))
        area = frame.groupby("wavelength").area
        assert area.nunique().eq(1).all()
        diag["eligible_tiles_by_wavelength"] = (area.first().reindex(WAVES)/2500).astype(int).to_dict()
        for key in ("debiased", "boundary_debiased"):
            arr = frame.pivot(index="gene", columns="wavelength", values=key).loc[run_genes, WAVES]
            endpoints.append(arr.to_numpy(copy=True))
        del frame
    diag.update(nmf_diag, included_tiles=len(lib), included_cells=int(sizes.sum()))
    return pb, endpoints, diag


def extract():
    paths = sorted((ROOT/"data/processed/GSE348499_full44").glob("*.h5ad"))
    if len(paths) != 44:
        raise ValueError(f"Expected 44 H5ADs, found {len(paths)}")
    parts, sections = [], []
    for path in paths:
        det, meta, _ = phase.scan([path])
        parts.append(det)
        sections.extend(meta)
        gc.collect()
    detected = pd.concat(parts, join="inner").sort_index(axis=1)
    common = detected.columns.tolist()
    sizes = np.array([r["cells"] for r in sections])
    order = [r["patient_id"] for r in sections]
    assert {r["condition"] for r in sections} == {"pCR", "RD"}
    labels = np.array([int(r["condition"] == "pCR") for r in sections])
    assert (len(set(order)), labels.sum(), sizes.sum(), len(common)) == (44, 25, 3251882, 5001)
    genes = phase.panel(detected, sizes, 2000, phase.KEY)
    panels = []
    for i in range(len(paths)):
        train = np.arange(len(paths)) != i
        panels.append(phase.panel(detected.iloc[train], sizes[train], 2000, phase.KEY))
    run_genes = sorted(set(genes).union(*panels))
    values, bulk = [], []
    for i, (path, info) in enumerate(zip(paths, sections), 1):
        pb, endpoints, info["tile_diagnostics"] = extract_slide(path, info, common, run_genes)
        values.append(endpoints)
        bulk.append(pb)
        gc.collect()
        print(f"Slide {i:2d}/44 {path.stem}: {info['tile_diagnostics']['included_tiles']} tiles, peak {peak_memory()/2**30:.3f} GiB", flush=True)
    return dict(common=common, genes=genes, run_genes=run_genes, panels=panels, order=order,
                labels=labels, sections=sections, values=np.asarray(values), bulk=np.asarray(bulk))


def assignments(labels):
    rng = np.random.default_rng(SEED)
    return np.vstack([labels, *[rng.permutation(labels) for _ in range(DRAWS)]])


def variance_prior(s2, df):
    """Batched form of the Smyth log-moment equations in pw.moderated_model."""
    if not (s2 > 0).any(axis=1).all():
        raise ValueError("Variance prior is not estimable")
    median = (np.median(s2, axis=1) if (s2 > 0).all() else
              np.nanmedian(np.where(s2 > 0, s2, np.nan), axis=1))
    logs = np.log(np.maximum(s2, median[:, None]*1e-8))
    excess = logs.var(axis=1, ddof=1) - special.polygamma(1, df/2)
    location = logs.mean(axis=1) - special.digamma(df/2) + np.log(df/2)
    d0 = np.full(len(s2), np.inf)
    prior = np.exp(location)
    valid = excess > 1e-12
    target = excess[valid]
    half = np.where(target > 1, 1/np.sqrt(target), 1/target + .5)
    for _ in range(10):
        half -= (special.polygamma(1, half)-target)/special.polygamma(2, half)
    if not np.allclose(special.polygamma(1, half), target, rtol=1e-10, atol=1e-14):
        raise ArithmeticError("Inverse trigamma failed")
    d0[valid] = 2*half
    prior[valid] = np.exp(location[valid]+special.digamma(half)-np.log(half))
    return d0, prior


def group_stats(centered, ss, draws):
    """Pooled and moderated t for independent labelings with fixed class sizes."""
    n = len(centered)
    n1 = draws.sum(1)[:, None]
    factor = 1/n1 + 1/(n-n1)
    effect = (draws @ centered)*factor
    s2 = np.maximum(ss-effect**2/factor, 0)/(n-2)
    d0, prior = variance_prior(s2, n-2)
    fraction = (n-2)/(n-2+d0)
    posterior = s2*fraction[:, None] + prior[:, None]*(1-fraction[:, None])
    se = np.sqrt(s2*factor)
    raw = np.divide(effect, se, out=np.zeros_like(effect), where=se>0)
    raw[(se == 0) & (effect != 0)] = np.copysign(np.inf, effect[(se == 0) & (effect != 0)])
    moderated = effect/np.sqrt(posterior*factor)
    return raw, moderated


def tail_hits(draw, observed):
    return (draw >= observed) | np.isclose(draw, observed, rtol=1e-12, atol=0)


def band_inference(x, labels, draws):
    """A family of genes with a common set of finite patients."""
    eb = pw.moderated_model(x, np.column_stack((np.ones(len(x)), labels)), [0, 1])
    center = x-x.mean(0)
    ss = (center**2).sum(0)
    raw, moderated = group_stats(center, ss, draws[:1])
    np.testing.assert_allclose(moderated[0], eb["t"], rtol=1e-8, atol=1e-9)
    hits = np.zeros(x.shape[1], dtype=int)
    # For fixed class sizes and a fixed gene, |pooled t| is monotone in
    # |mean difference|. Evaluate the actual t for the observed and null draws.
    factor = 1/labels.sum()+1/(len(labels)-labels.sum())
    for batch in np.array_split(draws[1:], 32):
        effect = (batch @ center)*factor
        se = np.sqrt(factor*np.maximum(ss-effect**2/factor, 0)/(len(x)-2))
        t = np.divide(abs(effect), se, out=np.zeros_like(effect), where=se>0)
        t[(se == 0) & (effect != 0)] = np.inf
        hits += tail_hits(t, abs(raw[0])).sum(0)
    return dict(effect=eb["effect"], t=raw[0], eb_t=eb["t"], eb_p=eb["p"],
                p=(1+hits)/(1+DRAWS))


def infer(cube, labels):
    # Eligibility is geometric. Within a slide and band all selected genes share it.
    finite = np.isfinite(cube)
    if not (finite == finite[:, :1, :]).all():
        raise ValueError("Unexpected gene-specific missing endpoints")
    valid = finite[:, 0, :]
    tests = {}
    for j, name in enumerate([*map(str, WAVES), "fine_vs_coarse"]):
        x = cube[:, :, j] if j < 3 else cube[:, :, 0]-cube[:, :, 2]
        mask = valid[:, j] if j < 3 else valid[:, 0] & valid[:, 2]
        y = labels[mask]
        result = band_inference(x[mask], y, assignments(y))
        for key in ["", "eb_"]:
            result[key+"bh"] = pw.adjust_pvalues(result[key+"p"])
        result.update(n_pcr=int(y.sum()), n_rd=int(len(y)-y.sum()))
        tests[name] = result
    mask = valid.all(1)
    y = labels[mask]
    draws = assignments(y)
    x = cube[mask]-cube[mask].mean(0)
    ss = (x*x).sum(0)
    hits = np.zeros((2, cube.shape[1]), int)
    observed = None
    for start in range(0, len(draws), 48):
        batch = draws[start:start+48]
        maxima = np.maximum.reduce([np.abs(group_stats(x[:, :, j].copy(order="C"), ss[:, j], batch))
                                    for j in range(len(WAVES))])
        if observed is None:
            observed = maxima[:, 0, :]
            maxima = maxima[:, 1:, :]
        hits += tail_hits(maxima, observed[:, None, :]).sum(axis=1)
    tests["omnibus"] = dict(n_pcr=int(y.sum()), n_rd=int(len(y)-y.sum()))
    for i, prefix in enumerate(["", "eb_"]):
        p = (1+hits[i])/(1+DRAWS)
        tests["omnibus"].update({prefix+"max_abs_t": observed[i], prefix+"p": p,
                                 prefix+"bh": pw.adjust_pvalues(p)})
        joint = np.stack([tests[str(w)][prefix+"p"] for w in WAVES])
        joint = pw.adjust_pvalues(joint)
        for j, w in enumerate(WAVES):
            tests[str(w)][prefix+"joint_bh"] = joint[j]
    return tests


def discovery_summary(tests, genes):
    summary = {}
    for prefix, method in [("", "randomization"), ("eb_", "empirical_bayes")]:
        q = np.array([tests[str(w)][prefix+"bh"] for w in WAVES])
        joint = np.array([tests[str(w)][prefix+"joint_bh"] for w in WAVES])
        summary[method] = dict(by_wavelength=(q < .05).sum(1), per_wavelength_union=(q < .05).any(0).sum(),
                               joint_6000_tests=(joint < .05).sum(), joint_unique_genes=(joint < .05).any(0).sum(),
                               fine_vs_coarse=(tests["fine_vs_coarse"][prefix+"bh"] < .05).sum(),
                               omnibus=(tests["omnibus"][prefix+"bh"] < .05).sum())
    # Annotate unique genes by their strongest marginal moderated test.
    p = np.array([tests[str(w)]["eb_p"] for w in WAVES])
    best = np.argmin(p, axis=0)
    top = []
    for g in np.argsort(p.min(0), kind="stable")[:10]:
        w = WAVES[best[g]]
        t = tests[str(w)]
        top.append(dict(gene=genes[g], wavelength_um=w, effect=t["effect"][g],
                        eb_t=t["eb_t"][g], eb_p=t["eb_p"][g], eb_bh=t["eb_bh"][g],
                        eb_joint_bh=t["eb_joint_bh"][g]))
    summary["top_genes_by_min_band_eb_p"] = top
    omnibus = tests["omnibus"]
    for prefix, name in [("", "randomization"), ("eb_", "empirical_bayes")]:
        p = omnibus[prefix+"p"]
        q = omnibus[prefix+"bh"]
        statistic = omnibus[prefix+"max_abs_t"]
        ids = np.lexsort((genes, -statistic, p))[:10]
        summary["top_omnibus_"+name] = [
            dict(gene=genes[j], max_abs_t=statistic[j], p=p[j], bh=q[j]) for j in ids]
    return summary


def fit_batch(x, y, held):
    """Solve independent L2 logit objectives by damped Newton; intercept is free."""
    x = np.concatenate((x, np.ones((*x.shape[:2], 1))), axis=2)
    held = np.column_stack((held, np.ones(len(held))))
    penalty = np.ones(x.shape[-1])
    penalty[-1] = 0
    beta = np.zeros((len(x), len(penalty)))
    xt = x.swapaxes(1, 2)
    for _ in range(40):
        eta = (x @ beta[:, :, None])[:, :, 0]
        prob = special.expit(eta)
        grad = (xt @ (prob-y)[:, :, None])[:, :, 0] + beta*penalty
        if abs(grad).max() < 2e-8:
            break
        hessian = xt @ (x * (prob*(1-prob))[:, :, None])
        hessian[:, np.arange(len(penalty)), np.arange(len(penalty))] += penalty
        step = np.linalg.solve(hessian, grad[:, :, None])[:, :, 0]
        change = (x @ step[:, :, None])[:, :, 0]
        loss = np.logaddexp(0, (1-2*y)*eta).sum(1) + .5*(beta**2*penalty).sum(1)
        descent = (step*grad).sum(1)
        rate = np.ones(len(x))
        for _ in range(24):
            candidate = beta-rate[:, None]*step
            new_loss = (np.logaddexp(0, (1-2*y)*(eta-rate[:, None]*change)).sum(1)
                        + .5*(candidate**2*penalty).sum(1))
            bad = new_loss > loss-1e-4*rate*descent+1e-12
            if not bad.any():
                break
            rate[bad] *= .5
        else:
            raise ArithmeticError("Logistic line search failed")
        beta = candidate
    else:
        raise ArithmeticError("Logistic gradient did not converge")
    return (held*beta).sum(1)


def auc_stat(case, control):
    """Mann-Whitney AUC with half credit for ties, optionally batched."""
    diff = case[..., :, None]-control[..., None, :]
    return ((diff > 0) + .5*(diff == 0)).mean(axis=(-2, -1))


def paired_comparison(combined, bulk, labels, rng):
    case, control = labels == 1, labels == 0
    c1, c0, b1, b0 = combined[case], combined[control], bulk[case], bulk[control]
    delta = auc_stat(c1, c0)-auc_stat(b1, b0)
    ci_draws = []
    for _ in range(100):
        a = rng.integers(len(c1), size=(100, len(c1)))
        b = rng.integers(len(c0), size=(100, len(c0)))
        ci_draws.extend(auc_stat(c1[a], c0[b])-auc_stat(b1[a], b0[b]))
    n_one = n_two = 0
    swaps = 19999
    for start in range(0, swaps, 200):
        switch = rng.integers(2, size=(min(200, swaps-start), len(labels))).astype(bool)
        f, g = np.where(switch, bulk, combined), np.where(switch, combined, bulk)
        null = auc_stat(f[:, case], f[:, control])-auc_stat(g[:, case], g[:, control])
        n_one += (null >= delta-1e-12).sum()
        n_two += (abs(null) >= abs(delta)-1e-12).sum()
    return dict(delta_auc=delta, percentile_ci95=np.quantile(ci_draws, [.025, .975]),
                paired_swap_p_one_sided=(1+n_one)/(1+swaps), paired_swap_p_two_sided=(1+n_two)/(1+swaps),
                bootstrap_replicates=len(ci_draws), paired_swaps=swaps)


def lopo(data, log_cpm):
    labels, order, names = data["labels"], data["order"], data["run_genes"]
    spatial = data["values"][:, 0, :, 0]
    bulk = log_cpm[:, pd.Index(data["common"]).get_indexer(names)]
    yall = assignments(labels)
    modes = ["spatial", "pseudobulk", "combined"]
    scores = {f"{mode}_k{k}": np.empty((len(yall), len(order))) for mode in modes for k in (10, 20)}
    details = []
    ref_scores = {}
    newton_scores = {}
    # The reference implementation creates all folds at once. Validate three complete
    # assignments a fold at a time to avoid retaining 44 copies of the design.
    references = [0, 1, 2]
    for i in range(len(order)):
        train = np.arange(len(order)) != i
        genes = data["panels"][i]
        ids = pd.Index(names).get_indexer(genes)
        blocks, raw, lists = [], [], []
        for x in (spatial[:, ids], bulk[:, ids]):
            valid = np.isfinite(x[train]).all(0) & (x[train].std(0) > 0)
            z = x[:, valid]
            scaler = phase.StandardScaler().fit(z[train])
            blocks.append(np.nan_to_num(scaler.transform(z), nan=0.))
            raw.append(z[train])
            lists.append(np.asarray(genes)[valid])
        centered = [x-x.mean(0) for x in raw]
        ss = (centered[0]**2).sum(0)
        fold = dict(held_out=order[i], candidate_genes=genes)
        for start in range(0, len(yall), 80):
            y = yall[start:start+80, train]
            _, moderated = group_stats(centered[0], ss, y)
            # Positive fold-/assignment-specific multipliers do not affect |mean difference| ranks.
            mean_diff = y @ centered[1]
            ranks = [np.argsort(-abs(v), axis=1, kind="stable")[:, :20] for v in (moderated, mean_diff)]
            if start == 0:
                for mode, rank, gl in zip(modes, ranks, lists):
                    fold[mode+"_ranked_top20"] = gl[rank[0]].tolist()
                # Independent sklearn checks of these held-out scores, including relabelings.
                for r in references:
                    yy = y[r]
                    ref_stats = [pw.moderated_model(raw[0], np.column_stack((np.ones(len(yy)), yy)), [0,1])["t"],
                                 raw[1][yy==1].mean(0)-raw[1][yy==0].mean(0)]
                    ref_ranks = [np.argsort(-abs(v), kind="stable")[:20] for v in ref_stats]
                    for a, b in zip(ranks, ref_ranks):
                        np.testing.assert_array_equal(a[r], b)
                    for k in (10, 20):
                        xs = [block[:, rank[:k]] for block, rank in zip(blocks, ref_ranks)]
                        for mode, xref in zip(modes, [*xs, np.column_stack(xs)]):
                            model = phase.LogisticRegression(C=1., solver="lbfgs", tol=1e-9, max_iter=300)
                            model.fit(xref[train], yy)
                            ref_scores[i,r,f"{mode}_k{k}"] = model.decision_function(xref[i:i+1])[0]
                            precise = phase.LogisticRegression(C=1., solver="newton-cholesky", tol=1e-11,
                                                               max_iter=100)
                            precise.fit(xref[train], yy)
                            newton_scores[i,r,f"{mode}_k{k}"] = precise.decision_function(xref[i:i+1])[0]
            top = [block.T[rank].transpose(0, 2, 1) for block, rank in zip(blocks, ranks)]
            for k in (10, 20):
                xs = [x[:, :, :k] for x in top]
                for mode, x in zip(modes, [*xs, np.concatenate(xs, axis=2)]):
                    fitted = fit_batch(np.ascontiguousarray(x[:, train, :]), y, x[:, i, :])
                    scores[f"{mode}_k{k}"][start:start+len(y), i] = fitted
        details.append(fold)
        if i % 5 == 0 or i == len(order)-1:
            print(f"LOPO {i+1}/{len(order)} folds, each with {DRAWS} null assignments", flush=True)
        peak_memory()
    max_error = max(abs(scores[k][r,i]-v) for (i,r,k), v in ref_scores.items())
    newton_error = max(abs(scores[k][r,i]-v) for (i,r,k), v in newton_scores.items())
    if newton_error > 1e-6:
        raise ArithmeticError(f"Batch logistic optimum differs from sklearn Newton by {newton_error}")
    for r in references:
        for k in scores:
            reference = [ref_scores[i,r,k] for i in range(len(order))]
            if phase.roc_auc_score(yall[r], reference) != phase.roc_auc_score(yall[r], scores[k][r]):
                raise ArithmeticError("Phase 3 sklearn LOPO AUC disagrees with batched fits")
    models = {}
    mask = yall.astype(bool)
    for name, decision in scores.items():
        a = decision[mask].reshape(len(yall), int(labels.sum()))
        b = decision[~mask].reshape(len(yall), len(order)-int(labels.sum()))
        auc = auc_stat(a, b)
        observed = phase.roc_auc_score(labels, decision[0])
        np.testing.assert_allclose(auc[0], observed)
        exceed = int((auc[1:] >= observed-1e-12).sum())
        models[name] = dict(auc=observed, extreme_draws=exceed, permutation_p=(1+exceed)/(1+DRAWS),
                            decision_scores=decision[0], permutation_aucs=auc[1:])
    holm = pw.adjust_pvalues([m["permutation_p"] for m in models.values()], "holm")
    for m, p in zip(models.values(), holm):
        m["holm_p"] = p
    rng = np.random.default_rng(SEED+1)
    paired = {f"k{k}": paired_comparison(scores[f"combined_k{k}"][0], scores[f"pseudobulk_k{k}"][0],
                                          labels, rng) for k in (10, 20)}
    return dict(models=models, combined_minus_pseudobulk=paired, folds=details, permutation_draws=DRAWS,
                seed=SEED, reference_sklearn_max_abs_score_error=max_error,
                reference_sklearn_newton_max_abs_score_error=newton_error,
                paired_method="Paired outcome-stratified patient bootstrap percentile CI; within-patient exchange of the two observed out-of-fold scores, one-sided improvement and two-sided absolute difference, +1 correction, seed 20261125. Conditional on these predictions.",
                method="LOPO: Phase 3 training detection panel, absolute moderated t (150 um) or absolute log-CPM mean difference, training-only StandardScaler, unpenalized intercept and L2 logistic C=1, k features per modality; all steps repeated for each labeling except label-independent fold transforms.")


def json_default(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            if np.isinf(value).any():
                raise ValueError("Infinite endpoint")
            return np.where(np.isnan(value), None, value).tolist()
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def strict_read(path):
    def reject(token):
        raise ValueError(f"Non-RFC-8259 constant {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def strict_write(path, data):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, default=json_default, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def finish(data, start):
    genes, run_genes, common = data["genes"], data["run_genes"], data["common"]
    sections, order, labels = data["sections"], data["order"], data["labels"]
    bulk = data["bulk"]
    total = bulk.sum(1)
    counts = pd.DataFrame(bulk, index=pd.Index(order, name="patient_id"), columns=common)
    meta = pd.DataFrame([dict(patient_id=s["patient_id"], sample_id=s["patient_id"], section_id=s["section_id"],
                              condition=s["condition"], input_cells=s["cells"], biological_library=int(lib))
                         for s, lib in zip(sections, total)])
    results = ROOT/"results"
    derived = ROOT/"data/derived"
    derived.mkdir(exist_ok=True, parents=True)
    log_cpm = np.log2(1+1e6*bulk/total[:, None])
    pb = pw.moderated_model(log_cpm, np.column_stack((np.ones(len(labels)), labels)), [0, 1])
    pb_test = {k: pb[k] for k in ["effect", "t", "p", "bh", "df", "df_total"]}
    ix = pd.Index(run_genes).get_indexer(genes)
    energy, boundary, marker, marker_boundary = [data["values"][:, j][:, ix, :] for j in range(4)]
    four = np.array([len(s["tile_diagnostics"]["measured_boundary_markers"]) == 4 for s in sections])
    families = {}
    for name, cube, mask in [("energy", energy, np.ones(len(labels), bool)),
                             ("boundary", boundary, np.ones(len(labels), bool)),
                             ("boundary_four_marker_subset", boundary, four),
                             ("marker_energy", marker, np.ones(len(labels), bool))]:
        families[name] = infer(cube[mask], labels[mask])
        print(f"Computed {name} for {mask.sum()} patients", flush=True)
    rho = [stats.spearmanr(families["energy"][str(w)]["effect"],
                           families["marker_energy"][str(w)]["effect"]).statistic for w in WAVES]
    marker_boundary_rho = []
    for j, w in enumerate(WAVES):
        x = marker_boundary[:, :, j]
        valid = np.isfinite(x).all(axis=1)
        effect = x[valid & (labels == 1)].mean(0) - x[valid & (labels == 0)].mean(0)
        marker_boundary_rho.append(stats.spearmanr(families["boundary"][str(w)]["effect"], effect).statistic)
    collar_rho = [stats.spearmanr(families["boundary"][str(w)]["effect"],
                                  families["boundary_four_marker_subset"][str(w)]["effect"]).statistic
                  for w in WAVES]
    pred = lopo(data, log_cpm)
    diagnostics = [s["tile_diagnostics"] for s in sections]
    included = sum(d["included_tiles"] for d in diagnostics)
    zero = sum(d["zero_library_tiles"] for d in diagnostics)
    eligible = {str(w): sum(d["eligible_tiles_by_wavelength"][w] for d in diagnostics) for w in WAVES}
    totals = dict(patients=len(order), pcr=int(labels.sum()), rd=int(len(labels)-labels.sum()),
                  input_cells=sum(s["cells"] for s in sections),
                  cells_on_positive_library_tiles=sum(d["included_cells"] for d in diagnostics),
                  cells_on_zero_library_tiles=sum(d["cells_on_zero_library_tiles"] for d in diagnostics),
                  positive_library_tiles=included, occupied_tiles=included+zero, zero_library_tiles=zero,
                  eligible_tiles_by_wavelength=eligible, biological_transcripts=int(total.sum()),
                  common_genes=len(common), selected_genes=len(genes))
    marker_groups = {k:[g for g in v if g in common] for k,v in phase.MARKERS.items()}
    assert sum(map(len, marker_groups.values())) == 13
    metadata = dict(cohort="GSE348499", schema_version="2.0", condition_contrast="pCR minus RD",
                    patient_order=order, labels=labels, wavelengths_um=WAVES, tile_size_um=50, seed=SEED,
                    nugget_power=2, probes=96, trace_mode="auto", permutations=DRAWS,
                    selection="Measured noncontrol Gene Expression intersection. Forced common Phase 3 KEY genes, then genes detected in >=2% of pooled cells ordered by decreasing detection with alphabetical ties; truncate to 2,000 and alphabetize.",
                    forced_markers=sorted(phase.KEY.intersection(common)),
                    composition="Section-local rank-6 NMF on the 256 most variable common genes by normalized tile expression.",
                    marker_compartments=marker_groups,
                    collar="Top quartile of mean per-cell counts of measured EPCAM/KRT8/KRT18/KRT19 on occupied tiles; within 150 um of a class-changing face, tile degree 4, positive library. Interior is other degree-4 tiles.",
                    energy="Signed nugget-debiased composition-adjusted energy",
                    boundary="D_partial, signed nugget-debiased collar-minus-interior contrast",
                    inference="Two-sided pooled t; 1,999 Monte Carlo patient label permutations preserve group sizes, shared across bands, +1 correction. Smyth t and parametric p per band and for within-patient 150 minus 1000. EB omnibus uses max absolute moderated t, with the prior re-estimated on every permutation; both max-t tests use their joint permutation null.",
                    multiplicity="BH within each wavelength (union counts distinct genes), over all 6,000 gene-band tests, over 2,000 fine-minus-coarse contrasts, and over 2,000 three-band maxima separately. Strict q < 0.05.",
                    four_marker_subset=dict(patients=np.asarray(order)[four], pcr=int(labels[four].sum()),
                                            rd=int(four.sum()-labels[four].sum())),
                    pseudobulk="Integer patient-by-gene raw counts from all common biological genes. Patient-level EB uses log2(1 + CPM) on the 5,001-gene common library; R count-based methods require the transposed raw counts CSV.")
    summary = dict(metadata=metadata, totals=totals, sections=sections,
                   discoveries={k:discovery_summary(v, genes) for k,v in families.items()},
                   composition_spearman_rho=rho, marker_boundary_effect_spearman_rho=marker_boundary_rho,
                   four_marker_boundary_effect_spearman_rho=collar_rho,
                   pseudobulk_eb_bh05=int((pb["bh"] < .05).sum()),
                   lopo={k:{a:b for a,b in v.items() if a not in ("decision_scores", "permutation_aucs")}
                         for k,v in pred["models"].items()},
                   combined_minus_pseudobulk=pred["combined_minus_pseudobulk"],
                   paired_method=pred["paired_method"], lopo_method=pred["method"],
                   lopo_sklearn_max_abs_error=pred["reference_sklearn_max_abs_score_error"],
                   lopo_sklearn_newton_max_abs_error=pred["reference_sklearn_newton_max_abs_score_error"])
    full = dict(metadata=metadata, totals=totals, sections=sections, genes=genes, common_genes=common,
                tests=families, pseudobulk_eb=pb_test, lopo=pred, composition_spearman_rho=rho,
                four_marker_boundary_effect_spearman_rho=collar_rho, marker_boundary_effect_spearman_rho=marker_boundary_rho,
                section_endpoints=dict(axes=["patient_order","genes","wavelengths_um"], energy=energy,
                                       boundary=boundary, marker_energy=marker, marker_boundary=marker_boundary),
                lopo_inputs=dict(genes=run_genes, signed_debiased_energy_150um=data["values"][:,0,:,0],
                                 pseudobulk_log2_1_plus_cpm=log_cpm[:, pd.Index(common).get_indexer(run_genes)]))
    assert totals["input_cells"] == totals["cells_on_positive_library_tiles"]+totals["cells_on_zero_library_tiles"]
    assert all((np.isfinite(v["auc"]) and 0 <= v["auc"] <= 1) for v in pred["models"].values())
    # Stage in the target filesystem and validate before replacing the versioned outputs.
    with tempfile.TemporaryDirectory(dir=results, prefix=".full44-") as tmp:
        tmp = Path(tmp)
        cpath, mpath = (tmp/f"{PREFIX}_pb_{tag}.csv" for tag in ("counts", "meta"))
        counts.to_csv(cpath)
        meta.to_csv(mpath, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(cpath, index_col=0), counts)
        pd.testing.assert_frame_equal(pd.read_csv(mpath), meta)
        documents = [(tmp/f"{PREFIX}_summary.json", summary), (tmp/f"{PREFIX}_physwave.json", full)]
        for path, doc in documents:
            strict_write(path, doc)
            check = strict_read(path)
            assert check["totals"] == totals and check["metadata"]["patient_order"] == order
            del check
        perf = dict(wall_seconds=time.perf_counter()-start, peak_rss_bytes=peak_memory(),
                    measurement="Wall clock from worker start through analysis, initial writes and strict re-read. Windows process lifetime peak working set.")
        perf["peak_rss_gib"] = perf["peak_rss_bytes"]/2**30
        for path, _ in documents:
            with path.open("r+b") as f:
                f.seek(-1, os.SEEK_END)
                assert f.read(1) == b"}"
                f.seek(-1, os.SEEK_END)
                f.write(b',"performance":'+json.dumps(perf, allow_nan=False).encode()+b"}")
            check = strict_read(path)
            assert check["performance"] == perf
            del check
        peak_memory()
        for path, _ in documents:
            os.replace(path, results/path.name)
        for path in (cpath, mpath):
            os.replace(path, derived/path.name)
    print("Verified both JSONs and count/metadata round-trip.", perf, flush=True)


if __name__ == "__main__":
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        finish(extract(), started)

