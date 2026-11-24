"""End-to-end latent-field and assay benchmarks; returns tables in memory."""
import os
import sys
import time
import threading
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score
from .cohort import analyze_cohort, adjust_pvalues
from .simulate import simulate_cohort, SCENARIOS


def benchmark_metrics(pvalues, truth, *, alpha=.05):
    """Gene-level calibration, BH false discovery proportion and detection performance.

    bh_fdr is the realized false discovery proportion in this replicate; its
    average across independent replicates estimates FDR. CI is Clopper-Pearson.
    """
    p, target = np.asarray(pvalues,float), np.asarray(truth,bool)
    if p.shape!=target.shape or p.ndim!=1 or not 0<alpha<1:
        raise ValueError("invalid benchmark inputs")
    valid = np.isfinite(p)
    p, target = p[valid],target[valid]
    if ((p<0)|(p>1)).any():
        raise ValueError("invalid p-values")
    rejected = adjust_pvalues(p)<=alpha
    null = ~target
    false = int(((p<=alpha)&null).sum())
    n0 = int(null.sum())
    ci = stats.binomtest(false,n0).proportion_ci() if n0 else (np.nan,np.nan)
    tpr = float(rejected[target].mean()) if target.any() else np.nan
    return dict(n_tested=len(p), n_null=n0, n_alternative=int(target.sum()),
                false_positives=false, fpr=false/n0 if n0 else np.nan, fpr_ci=tuple(ci),
                lambda_gc=float(np.median(stats.chi2.isf(p[null],1))/stats.chi2.ppf(.5,1)) if n0 else np.nan,
                bh_fdr=float((rejected&null).sum()/max(1,rejected.sum())), bh_discoveries=int(rejected.sum()),
                power=tpr, tpr=tpr, raw_power=float((p[target]<=alpha).mean()) if target.any() else np.nan,
                auroc=float(roc_auc_score(target,-p)) if target.any() and null.any() else np.nan,
                auprc=float(average_precision_score(target,-p)) if target.any() and null.any() else np.nan)


def _resident_bytes():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss
    except ImportError:
        if sys.platform=="win32":
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD)] + [
                    (s,ctypes.c_size_t) for s in ("peak","working","a","b","c","d","e","f")]
            counters = Counters()
            kernel = ctypes.windll.kernel32
            handle = wintypes.HANDLE(kernel.GetCurrentProcess())
            if not ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(counters),ctypes.sizeof(counters)):
                raise ctypes.WinError()
            return counters.working
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)


def run_benchmark(scenario="strict_null", *, simulation=None, assay_modes=("latent","counts"),
                  alpha=.05, randomization=None, **sim_options):
    """Evaluate adjusted-energy omnibus inference on matched latent/count sections.

    Null genes include pure mean/composition interventions for the adjusted spatial
    estimand. Leakage is |between-group adjusted effect| / |total effect|, summed
    over targeted gene-band pairs. Boundary localization is the fraction of
    targeted genes with positive fine-band collar-minus-interior group shift.
    Peak RAM is sampled process resident memory in bytes.
    """
    from . import analyze_section
    started = time.perf_counter()
    peak = [_resident_bytes()]
    stop = threading.Event()
    def sample():
        while not stop.wait(.01):
            peak[0] = max(peak[0],_resident_bytes())
    monitor = threading.Thread(target=sample,daemon=True)
    monitor.start()
    try:
        sim = simulation if simulation is not None else simulate_cohort(scenario,**sim_options)
        summaries, details = [], {}
        for mode in assay_modes:
            if mode not in ("latent","counts"):
                raise ValueError("unknown assay benchmark")
            frames = [analyze_section(ad,sim.wavelengths,layer="latent" if mode=="latent" else None,
                                      nugget_power=None,
                                      reference="none", collar=ad.obs.collar.to_numpy(),
                                      interior=ad.obs.interior.to_numpy()) for ad in sim.sections]
            sections = pd.concat(frames,ignore_index=True)
            res = analyze_cohort(sections,**(randomization or {}))
            omni,bands = res["omnibus"],res["bands"]
            truth = omni.gene.isin(sim.affected_genes) & (sim.scenario in SCENARIOS[-2:])
            metrics = benchmark_metrics(omni.p,truth,alpha=alpha)
            subset = bands[bands.gene.isin(sim.affected_genes)].copy()
            hits = []
            if sim.target_wavelength is not None:
                for _, group in subset.groupby("gene"):
                    amp = group.t.abs()
                    if amp.notna().any():
                        best = group.loc[amp==amp.max(),"wavelength"]
                        hits.append(float((best==sim.target_wavelength).sum()/len(best)))
            targets = sections[sections.gene.isin(sim.affected_genes)]
            leakage, localization = np.nan, np.nan
            if len(targets):
                fields = ["total","adjusted","boundary"]
                means = targets.groupby(["patient_id","group","gene","wavelength"])[fields].mean()
                means = means.groupby(["group","gene","wavelength"]).mean()
                delta = means.loc[1]-means.loc[0]
                if sim.scenario=="pure_composition_shift" and delta.total.abs().sum()>0:
                    leakage = delta.adjusted.abs().sum()/delta.total.abs().sum()
                if sim.scenario=="macro_to_boundary_redistribution":
                    fine = delta.xs(sim.target_wavelength,level="wavelength").boundary.dropna()
                    localization = (fine>0).mean() if len(fine) else np.nan
            summaries.append(dict(scenario=sim.scenario,mode=mode,**metrics,
                                  scale_localization_accuracy=np.mean(hits) if hits else np.nan,
                                  composition_leakage=leakage,boundary_localization=localization))
            details[mode] = dict(sections=sections,**res)
        peak[0] = max(peak[0],_resident_bytes())
        return dict(summary=pd.DataFrame(summaries),details=details,
                    wall_seconds=time.perf_counter()-started,peak_ram_bytes=peak[0])
    finally:
        stop.set()
        monitor.join()
