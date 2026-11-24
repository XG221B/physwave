"""Reproduce Figure 2 simulation and regular-grid scaling results on Windows."""
import os
import sys

# Set before importing NumPy, including in spawned workers.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import json
import ctypes
from ctypes import wintypes
import multiprocessing as mp
import threading
import time
import tracemalloc
try:
    import winreg
except ImportError:
    winreg = None
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from scipy import stats, __version__ as scipy_version
from sklearn import __version__ as sklearn_version
from sklearn.metrics import average_precision_score, roc_auc_score
import physwave as pw
from _sim_comparators import (
    PITCH, WAVES, RADII, NGENES, SCENARIOS, PW, MORAN, PB, BIO, EDGE, TOTAL, UNADJ,
    NAIVE, EB, DEBIAS, assignments, endpoints, geometry, patients, randomize, simulate,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261124
ARMS = (5, 10, 20)
EFFECTS = (.5, 1.25)
NULL_REPS = 1000
ALT_REPS = 200
ALPHA = .05


def streams(*keys):
    # Independent field, assay, measurement-error, patient and naive-label RNG streams.
    return [np.random.default_rng(s) for s in np.random.SeedSequence([SEED, *keys]).spawn(7)]


def null_batch(task):
    arm, start, end = task
    rows = []
    for rep in range(start, end):
        field, _, _, _, _, labels, naive = streams(1, arm, rep)
        rate, mix, _ = simulate(field, arm, "strict_null", 0.)
        sections = endpoints(rate, mix, "strict_null")
        group = (np.arange(2*arm) >= arm).astype(float)
        design = np.column_stack((np.ones(len(group)), group))
        plan = assignments(len(group), labels)
        adj = patients(sections[PW])
        # Comparable genes are moderated within band, then Bonferroni across bands.
        eb = [pw.moderated_model(adj[:, :, b], design, [0, 1])["p"][0]
              for b in range(len(WAVES))]
        row = {EB: min(1., len(eb)*min(eb))}
        for method in (PW, MORAN, PB):
            row[method] = randomize(patients(sections[method][:, :1]), plan)[0].item()
        row[NAIVE] = randomize(sections[PW][:, :1], assignments(4*arm, naive))[0].item()
        rows.append(row)
    return arm, rows


def calibration(rows):
    out = {}
    for method in rows[0]:
        p = np.array([r[method] for r in rows])
        assert len(p) == NULL_REPS and ((p > 0) & (p <= 1)).all()
        levels = {}
        for a in (.01, .05, .10):
            k = int(np.count_nonzero(p <= a))
            interval = stats.binomtest(k, len(p)).proportion_ci(method="wilson")
            levels[f"{a:.2f}"] = dict(rejections=k, fpr=k/len(p), wilson95=list(interval))
        q = (np.arange(200)+.5)/200
        out[method] = dict(n_cohorts=len(p), fpr=levels,
                           lambda_gc=np.median(stats.chi2.isf(p, 1))/stats.chi2.ppf(.5, 1),
                           expected_neglog10p=(-np.log10(q)).tolist(),
                           observed_neglog10p=(-np.log10(np.quantile(p, q))).tolist())
    return out


def metrics(p, target):
    bh = pw.adjust_pvalues(p) <= ALPHA
    return dict(target_nominal_call_rate=np.mean(p[target] <= ALPHA),
                target_bh_call_rate=bh[target].mean(), background_nominal_call_rate=np.mean(p[~target] <= ALPHA),
                background_bh_call_rate=bh[~target].mean(),
                bh_discoveries=float(bh.sum()))


def summarize_method(scenario, method, sections, target, plan):
    y = patients(sections[method])
    p, score = randomize(y, plan)
    m = metrics(p, target)
    if scenario == SCENARIOS[0] and method != PB:
        m["false_architecture_call_rate"] = m["target_nominal_call_rate"]
    if scenario == SCENARIOS[1]:
        m["composition_leakage_call_rate"] = m["target_nominal_call_rate"]
        if method == PW:
            def contrast(values):
                vals = patients(values)[:, target]
                return np.abs(vals[len(vals)//2:].mean(0) - vals[:len(vals)//2].mean(0)).sum()
            m["adjusted_to_total_absolute_effect_ratio"] = contrast(sections[PW])/contrast(sections[TOTAL])
    if scenario in SCENARIOS[2:]:
        rejected = pw.adjust_pvalues(p) <= ALPHA
        m.update(tpr_at_bh_005=m["target_bh_call_rate"],
                 actual_bh_fdr=np.sum(rejected & ~target)/max(1, rejected.sum()),
                 auroc=roc_auc_score(target, -p), auprc=average_precision_score(target, -p))
    if scenario == SCENARIOS[2] and method in (PW, MORAN):
        fine, coarse = np.abs(score[target]).T
        m["fine_vs_coarse_localization_accuracy"] = np.mean((fine > coarse) + .5*(fine == coarse))
    if scenario == SCENARIOS[3] and method in (BIO, EDGE):
        # True ROI versus negative-control ROI, on a prespecified fine band.
        def shift(key):
            v = patients(sections[key])[:, target, 0]
            return v[len(v)//2:].mean(0) - v[:len(v)//2].mean(0)
        bio, edge = shift(BIO), shift(EDGE)
        a, b = (bio, edge) if method == BIO else (edge, bio)
        m["positive_fine_collar_shift_rate"] = (a > 0).mean()
        m["collar_attribution_rate"] = np.mean((a > 0) & (a > b))
        if method == BIO:
            m["boundary_localization_accuracy"] = m["collar_attribution_rate"]
    return m


def assay_fields(rate, rng_nb, rng_poisson, exposure_rng, include_poisson):
    exposure = 20*exposure_rng.lognormal(0, .15, rate.shape[:2])
    mu = exposure[..., None]*rate
    nb = rng_nb.poisson(rng_nb.gamma(30., mu/30.))
    yield "latent", rate, None
    yield "nb_count", nb/exposure[..., None], None
    if include_poisson:
        yield "poisson", rng_poisson.poisson(mu)/exposure[..., None], exposure


def alternative(task):
    arm, scenario_id, effect_id, rep = task
    scenario, effect = SCENARIOS[scenario_id], EFFECTS[effect_id]
    f, nb, poisson, ex, noise, labels, _ = streams(2, *task)
    rate, mix, kinds = simulate(f, arm, scenario, effect)
    target = kinds == scenario
    plan = assignments(2*arm, labels)
    out = []
    perturb = noise.normal(size=mix.shape)
    methods = [(PW, PB, MORAN), (PW, TOTAL, UNADJ), (PW, MORAN, PB), (BIO, EDGE, PW, MORAN)][scenario_id]
    for assay, values, exposure in assay_fields(rate, nb, poisson, ex, scenario_id == 0):
        for sd in ((0., .05, .15) if scenario_id == 1 else (0.,)):
            measured = np.clip(mix + sd*perturb, 0., 1.)
            sec = endpoints(values, measured, scenario, poisson_exposure=exposure)
            for method in (*methods, DEBIAS) if exposure is not None else methods:
                key = (arm, scenario, effect, assay, sd, method)
                out.append((key, summarize_method(scenario, method, sec, target, plan)))
    return out


def validation_and_fixture():
    rng = streams(3)[0]
    y, mix, _ = simulate(rng, 5, SCENARIOS[1], EFFECTS[-1])
    mesh, _, _, bank, _, weights = geometry()
    design = np.column_stack([mix[:, 0], 1-mix[:, 0]])
    sec = endpoints(y, mix, "fixture")
    # Generate a pure C beta field for every patient, section and gene.
    beta = rng.normal(size=(2, NGENES))
    fixture = mix[..., None]*beta[0] + (1-mix[..., None])*beta[1]
    exact = endpoints(fixture, mix, "fixture")
    residual = float(exact[PW].max())
    fraction = residual/exact[TOTAL].max()
    assert fraction < 1e-20
    for j, band in enumerate(bank):
        proj = pw.composition_basis(band, design)
        energies = proj.energies(y[:, 0])
        np.testing.assert_allclose(sec[PW][0, :, j], energies.adjusted, atol=1e-12)
        np.testing.assert_allclose(sec[TOTAL][0, :, j], energies.total, atol=1e-12)
        np.testing.assert_allclose(sec[BIO][0, :, j], pw.QuadraticForm(
            proj, "boundary", weights[0]).energy(y[:, 0]), atol=1e-12)
    exposures = 20*rng.lognormal(0, .15, mix.shape)
    counts = rng.poisson(exposures[..., None]*y)
    check = endpoints(counts/exposures[..., None], mix, "fixture", poisson_exposure=exposures)
    form = pw.QuadraticForm(pw.composition_basis(bank[0], design))
    reference = pw.poisson_debiased(counts[:, 0, 0], exposures[:, 0], form)
    np.testing.assert_allclose(check[DEBIAS][0, 0, 0], reference, atol=1e-12)
    v = patients(sec[PW])
    expected = pw.patient_randomization(v, np.arange(10) >= 5)["p_omnibus"]
    np.testing.assert_allclose(randomize(v, assignments(10, rng))[0], expected, atol=1e-14)
    return dict(formula="y = C beta", max_adjusted_energy=residual,
                max_total_energy=exact[TOTAL].max(), max_adjusted_over_max_total=fraction,
                tolerance_ratio=1e-20, sections=len(mix.T), genes=NGENES)


def explorer():
    field, nb, pois, exp, _, labels, _ = streams(4)
    rate, mix, kinds = simulate(field, 10, "demo", EFFECTS[-1])
    _, y, _ = list(assay_fields(rate, nb, pois, exp, False))[-1]
    sec = {k: patients(v) for k, v in endpoints(y, mix, "demo").items()}
    adj, total = sec[PW], sec[TOTAL]
    comp = np.maximum(0., total-adj)
    delta = adj[10:].mean(0) - adj[:10].mean(0)
    p, score = randomize(adj, assignments(20, labels))
    q = pw.adjust_pvalues(p)
    features = []
    for i, kind in enumerate(kinds):
        peak = int(np.argmax(np.abs(score[i])))
        strip = adj[:, i, peak]
        bands = [dict(wavelength_um=w, e_comp=comp[:, i, b].mean(), e_adj=adj[:, i, b].mean())
                 for b, w in enumerate(WAVES)]
        features.append(dict(feature=f"g{i:03d}", simulation_truth=str(kind), bands=bands,
                             peak_wavelength_um=WAVES[peak], delta_e_adj=delta[i, peak],
                             fine_vs_coarse=delta[i, 0]-delta[i, 1],
                             comp_share=comp[:, i, peak].sum()/total[:, i, peak].sum(),
                             boundary_d=sec[BIO][10:, i, peak].mean()-sec[BIO][:10, i, peak].mean(),
                             pvalue=p[i], fdr=q[i], patient_values=dict(
                                 control=strip[:10].tolist(), case=strip[10:].tolist())))
    return dict(cohort_name="PhysWave mixed NB simulation", n_patients_case=10, n_patients_ctrl=10,
                wavelengths_um=WAVES, features=features, seed_path=[SEED, 4],
                inference="Patient max-|t| adjusted-energy omnibus, BH across all 15 genes.")


def scale_run(task):
    nodes, rep = task
    shapes = {1000: (25, 40), 4000: (50, 80), 15000: (100, 150), 50000: (200, 250)}
    rng = streams(5, nodes, rep)[0]
    process = psutil.Process()
    baseline = process.memory_info().rss
    tracemalloc.start()
    start = time.perf_counter()
    shape = shapes[nodes]
    mesh = pw.grid_mesh(np.ones(shape, bool), PITCH)
    bank = pw.filter_bank(mesh, WAVES, tolerance=1e-9)
    assert all(pw.scale_eligibility(mesh, w).all() for w in WAVES)
    c = (.5 + .2*np.cos(mesh.coordinates[:, :1]*(2*np.pi/90)))
    projections = [pw.composition_basis(b, c) for b in bank]
    forms = [pw.QuadraticForm(p) for p in projections]
    traces = [pw.geometry_traces(form, mode="auto", max_colors=256, probes=48,
                                seed=SEED+b, block_size=16) for b, form in enumerate(forms)]
    pre = time.perf_counter()-start
    filtering = generation = checksum = 0.
    for offset in range(0, 1000, 16):
        start = time.perf_counter()
        y = rng.normal(size=(nodes, min(16, 1000-offset)))
        generation += time.perf_counter()-start
        start = time.perf_counter()
        for proj, form, trace, v in zip(projections, forms, traces, pw.apply_bank(bank, y)):
            energy = proj.energies_from_filtered(v).adjusted
            for j, observed in enumerate(energy):
                ref = pw.global_permutation(y[:, j], form, trace, observed=observed)
                checksum += observed + ref.mean + ref.variance
        filtering += time.perf_counter()-start
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(nodes=nodes, replicate=rep, genes=1000, grid_shape=shape, block_size=16,
                preprocessing_seconds=pre, filtering_and_moments_seconds=filtering,
                input_generation_seconds=generation, rss_baseline_bytes=baseline,
                peak_rss_bytes=process.memory_info().peak_wset, tracemalloc_peak_bytes=traced_peak,
                eligible_wavelength_range_um=[2*PITCH, PITCH*np.hypot(shape[0]-1, shape[1]-1)],
                wavelength_certificates=[b.polynomial.error_bound for b in bank],
                trace_approximate=[g.approximate for g in traces], trace_probes=[g.probes for g in traces],
                checksum=checksum)


def memory_job():
    """Apply a Windows job-wide commit ceiling before creating any worker processes."""
    size = ctypes.c_size_t

    class Basic(ctypes.Structure):
        _fields_ = [("per_process_time", ctypes.c_int64), ("per_job_time", ctypes.c_int64),
                    ("flags", wintypes.DWORD), ("min_ws", size), ("max_ws", size),
                    ("active_processes", wintypes.DWORD), ("affinity", size),
                    ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io_counters", ctypes.c_uint64*6),
                    ("process_limit", size), ("job_limit", size),
                    ("peak_process_commit", size), ("peak_job_commit", size)]

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    for name, args in [
        ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.POINTER(Extended), wintypes.DWORD]),
        ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE]),
        ("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.POINTER(Extended),
                                       wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)])]:
        getattr(api, name).argtypes = args
    handle = api.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
    info.job_limit = 6_000_000_000
    if not handle or not api.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not api.AssignProcessToJobObject(handle, wintypes.HANDLE(-1)):
        raise ctypes.WinError(ctypes.get_last_error())

    def accounting():
        if not api.QueryInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(job_commit_limit_bytes=info.job_limit, os_peak_job_commit_bytes=info.peak_job_commit)
    return accounting


class MemoryMonitor:
    """Sample the whole benchmark process tree, including Windows interpreter launchers."""
    def __init__(self):
        self.proc = psutil.Process()
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def monitor(self):
        while not self.stop.is_set():
            rss = 0
            for proc in [self.proc, *self.proc.children(recursive=True)]:
                try:
                    rss += proc.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            self.peak = max(self.peak, rss)
            if rss > 7_000_000_000:
                for child in self.proc.children(recursive=True):
                    child.kill()
                os._exit(80)
            self.stop.wait(.05)


def write(name, payload):
    path = ROOT / "results" / (name+".json")
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    path.write_text(encoded+"\n", encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(encoded)


def main():
    start = time.perf_counter()
    job_accounting = memory_job() if sys.platform == "win32" else (lambda: {})
    monitor = MemoryMonitor()
    monitor.thread.start()
    workers = max(1, min(5, int(psutil.virtual_memory().available//500_000_000)))
    def sizes(a):
        return f"{a}v{a}"
    sim_meta = dict(seed=SEED, patients_per_arm=ARMS, sections_per_patient=2,
                    grid_shape=[12, 12], pitch_um=PITCH, wavelengths_um=WAVES, moran_radii_um=RADII,
                    labels="Control then case. Two-sided balanced max-|t| across bands/radii; equal section weights.",
                    randomization={"5v5": "all 252", "10v10": "1999 Monte Carlo +1", "20v20": "1999 Monte Carlo +1"},
                    composition="Band-specific least squares on the measured two-component mixture. Moran uses exactly the same fitted coefficient before computing disk-neighborhood I.",
                    fields="Centered unit-RMS Fourier pairs. Independent lognormal patient amplitudes, random phases and intercepts, two AR(1) innovations per patient (rho=0.8).",
                    pseudobulk="Section mean of linear expression or known-exposure rates, then equal section weights.")
    fixture = validation_and_fixture()
    groups = defaultdict(list)
    summaries = defaultdict(list)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        tasks = [(a, i, min(i+10, NULL_REPS)) for a in ARMS for i in range(0, NULL_REPS, 10)]
        for arm, rows in pool.map(null_batch, tasks):
            groups[arm].extend(rows)
        null = dict(**sim_meta, cohorts_per_size=NULL_REPS, assay="latent", genes_simulated=NGENES,
                    inference_unit="One prespecified sentinel gene (g000) per independent cohort for every method; 95% Wilson intervals across cohorts.",
                    eb="Moderation across 12 genes within each band, two-sided moderated t and Bonferroni minimum p across bands.",
                    naive="Identical adjusted-energy endpoint; permute individual sections (1999 draws +1) ignoring patient.",
                    seed_scheme="[seed,1,arm,replicate]", results={sizes(a): calibration(groups[a]) for a in ARMS})
        write("sim_null_calibration", null)
        print(f"Completed {NULL_REPS*3} null cohorts in {time.perf_counter()-start:.1f}s", flush=True)
        tasks = [(a,s,e,r) for a in ARMS for s in range(4) for e in range(len(EFFECTS)) for r in range(ALT_REPS)]
        for rows in pool.map(alternative, tasks, chunksize=3):
            for key, m in rows:
                summaries[key].append(m)
    rows = []
    for (a, scenario, effect, assay, sd, method), item in summaries.items():
        assert len(item) == ALT_REPS
        fields = {k: np.mean([i[k] for i in item]) for k in item[0]}
        se = {k: np.std([i[k] for i in item], ddof=1)/np.sqrt(ALT_REPS) for k in item[0]}
        rows.append(dict(size=sizes(a), scenario=scenario, effect=effect, assay=assay,
                         proportion_noise_sd=sd, method=method, metrics=fields, monte_carlo_se=se))
    write("sim_scenarios", dict(**sim_meta, independent_cohorts_per_cell=ALT_REPS,
          seed_scheme="[seed,2,arm,scenario_index,effect_index,replicate]", effect_sizes=EFFECTS,
          scenario_order=SCENARIOS, genes_per_cohort=NGENES, affected_genes_per_cohort=NGENES//3,
          assays="Matched latent and NB counts (size 30), plus independent Poisson counts for mean shift. Known exposure 20*LogNormal(0,0.15).",
          proportion_noise="Gaussian additive error, SD in absolute fraction units, clipped to [0,1]; second fraction is the complement. Same error draw scaled for both noise levels.",
          inference="Calls at nominal p<=0.05 and within-cohort BH q<=0.05. Actual BH FDR is mean replicate V/max(R,1). AUROC and average precision use omnibus p-values with ties. Monte Carlo standard errors use cohorts as replicates.",
          interventions="Mean adds effect units. Composition raises spatial mixture amplitude by 0.16*effect with target loading 5. Micro adds effect units RMS to the fine wave. Boundary redistributes an equal-RMS effect from a coarse wave to a fine wave confined near the left interface, with an intervention phase independent of background.",
          localization="Micro: largest absolute standardized patient contrast across bands/radii, ties half-credit. Boundary: positive fine-band biological collar shift exceeding the acquisition-edge shift. All affected genes count. Mean-only DE has no scale; global energy and global Moran have no collar prediction.",
          fixture=fixture, results=rows))
    demo = explorer()
    write("sim_explorer_demo", demo)
    print(f"Completed {len(tasks)} alternative cohorts and explorer in {time.perf_counter()-start:.1f}s", flush=True)
    runs = []
    for nodes in (1000, 4000, 15000, 50000):
        for rep in range(3):
            # One fresh process per timed run gives an independent OS peak working set.
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
                runs.append(pool.submit(scale_run, (nodes, rep)).result())
        print(f"Completed scaling {nodes} nodes", flush=True)
    monitor.stop.set()
    monitor.thread.join()
    if winreg is not None:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    else:
        import platform
        processor = platform.processor() or platform.machine() or "Linux CPU"
    summary = []
    for n in (1000, 4000, 15000, 50000):
        subset = [r for r in runs if r["nodes"] == n]
        summary.append(dict(nodes=n, median_preprocessing_seconds=np.median([r["preprocessing_seconds"] for r in subset]),
                            median_filtering_and_moments_seconds=np.median([r["filtering_and_moments_seconds"] for r in subset]),
                            max_peak_rss_bytes=max(r["peak_rss_bytes"] for r in subset)))
    write("cpu_scaling", dict(processor=processor, logical_threads=psutil.cpu_count(),
          physical_cores=psutil.cpu_count(logical=False), physical_ram_bytes=psutil.virtual_memory().total,
          simulation_workers=workers, scaling_workers=1, blas_threads_per_worker=1,
          python=sys.version, versions=dict(numpy=np.__version__, scipy=scipy_version,
          sklearn=sklearn_version, psutil=psutil.__version__, physwave=pw.__version__),
          seed=SEED, pitch_um=PITCH, wavelengths_um=WAVES, **job_accounting(),
          numerical_tolerance=1e-9, trace_method="auto, color limit 256; Hutch++ with 48 probes per quantity when exceeded; filter tolerance does not bound trace sampling error.",
          rss_method="Per-run Windows OS peak working set; includes Python imports. Process-tree sum sampled every 50 ms during full benchmark.",
          benchmark_tree_sampled_peak_rss_bytes=monitor.peak, wall_seconds=time.perf_counter()-start,
          timing="Three fresh processes per size, executed sequentially. First timer includes mesh, bank, projection and traces. Second timer includes actual filtering and global permutation moments for 1000 streamed genes at both bands. Allocation of input and random input generation timed separately. tracemalloc active.",
          results=summary, replicates=runs))
    print(f"All outputs verified in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
