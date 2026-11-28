"""Compare PhysWave and official DESpace2 on the same negative-binomial count matrices."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from _r_runtime import run_r
from _sim_comparators import NGENES, SCENARIOS, assignments, geometry, patients, randomize, simulate
from run_nugget_debias_ablation import ARM, NUG, score_sections
from run_sim_benchmark import EFFECTS, SEED, streams
from run_v2_normalization_ablation import BACKGROUND, CASES, SIZE

OUT = ROOT / "results/v2_despace2_full_ablation.json"
POSITIVE = "domain_interaction_control"
GENES = [f"g{i:02d}" for i in range(NGENES)]
BG_RATES = np.repeat([rate for _, rate in BACKGROUND], [n for n, _ in BACKGROUND])
PANEL = GENES + [f"bg{i:03d}" for i in range(len(BG_RATES))]
CASES_WITH_CONTROL = (*CASES, (POSITIVE, 2.0))


def draw_counts(scenario, effect, rep):
    if scenario == "strict_null":
        keys = (1, ARM, rep)
    elif scenario == POSITIVE:
        keys = (8, ARM, rep)
    else:
        keys = (2, ARM, SCENARIOS.index(scenario), EFFECTS.index(effect), rep)
    field, nb, _, exposure_rng, _, labels, _ = streams(*keys)
    rate, mix, kinds = simulate(field, ARM, "strict_null" if scenario == POSITIVE else scenario, effect)
    target = kinds == scenario
    if scenario == POSITIVE:
        xy = geometry()[0].coordinates
        quadrant = (xy >= np.median(xy, axis=0)).all(axis=1)
        # A shared domain gains expression in cases while the section mean is preserved.
        shift = np.where(quadrant, effect, -effect * quadrant.sum() / (~quadrant).sum())
        target = np.arange(NGENES) < NGENES // 3
        rate[:, 2 * ARM:, target] += shift[:, None, None]
    exposure = 20 * exposure_rng.lognormal(0, .15, mix.shape)
    counts = nb.poisson(nb.gamma(SIZE, exposure[..., None] * rate / SIZE))
    bg_rng = np.random.default_rng(np.random.SeedSequence([SEED, *keys], spawn_key=(7,)))
    bg = bg_rng.poisson(bg_rng.gamma(SIZE, exposure[..., None] * BG_RATES / SIZE))
    matrix = np.concatenate((counts, bg), axis=2).astype("<i4")
    return matrix, mix, target, assignments(2 * ARM, labels)


def prepare_cohort(folder, scenario, effect, rep):
    matrix, mix, target, plan = draw_counts(scenario, effect, rep)
    # Disk order is section, site, gene. Reopen the actual exchange file for PhysWave.
    data = np.ascontiguousarray(matrix.swapaxes(0, 1))
    path = folder / f"{scenario}-{rep:03d}.bin"
    data.tofile(path)
    shared = np.memmap(path, dtype="<i4", mode="r", shape=data.shape)
    digest = hashlib.sha256(shared).hexdigest()
    if not np.array_equal(shared, data):
        raise ValueError("Shared count matrix changed during export")
    lib = shared.sum(axis=2)
    if np.any(lib <= 0):
        raise ValueError("Empty measured library")
    y = np.log1p(shared[:, :, :NGENES] * (10000.0 / lib[:, :, None])).swapaxes(0, 1)
    boundary = scenario == SCENARIOS[3]
    scores, *_ = score_sections(y, mix, boundary, fixture=True)
    endpoint = scores["biological" if boundary else "energy"][NUG[0]]
    p, _ = randomize(patients(endpoint), plan)
    return dict(scenario=scenario, replicate=rep, file=path.name, sha256=digest,
                target=np.flatnonzero(target).tolist(), physwave_p=p.tolist())


def rates(p, target, signal):
    # At 5%, BH step-up compares the r-th sorted p with r/(20*m).
    # Form the rational cutoff with one division: discrete Monte Carlo p-values
    # can equal it exactly, e.g. 0.0125 at rank 3 of 12.
    ordered = np.sort(p)
    passing = np.flatnonzero(ordered <= np.arange(1, len(p)+1) / (20*len(p)))
    reject = p <= ordered[passing[-1]] if passing.size else np.zeros(len(p), dtype=bool)
    false = reject & ~target if signal else reject
    return {"nominal": float((p[target] <= .05).mean()), "bh": float(reject[target].mean()),
            "fdp": float(false.sum() / max(1, reject.sum()))}


def summarize_cohorts(pristine, reps):
    summary = {}
    for scenario, rows in pristine.items():
        columns = {}
        signal = scenario in (*SCENARIOS[2:], POSITIVE)
        for row in rows:
            target = np.isin(np.arange(NGENES), row["target"])
            methods = {"physwave":row["physwave_p"], **{f"despace{k}":v for k,v in row["despace_p"].items()}}
            for method, values in methods.items():
                p = np.asarray(values, float)
                if p.shape != (NGENES,) or not np.all(np.isfinite(p) & (p>=0) & (p<=1)):
                    raise ValueError(f"Incomplete or invalid P values: {scenario}, {method}")
                columns.setdefault(method, []).append(rates(p,target,signal))
        tables = {method: pd.DataFrame(rr) for method,rr in columns.items()}
        item = {method: {name: {"mean":float(a.mean()), "mc_se":float(a.sem()) if reps>1 else None}
                         for name,a in t.items()} for method,t in tables.items()}
        # Paired bootstrap across complete cohorts, preserving within-cohort gene correlation.
        metric = "bh" if signal else "nominal"
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0,reps,(5000,reps))
        item["paired_differences"] = {}
        for method, t in tables.items():
            if method == "physwave":
                continue
            delta = (tables["physwave"][metric] - t[metric]).to_numpy()
            item["paired_differences"][method] = dict(metric=metric, mean=float(delta.mean()),
                ci95=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist())
        summary[scenario] = item
    return summary


def write_design(folder):
    xy = geometry()[0].coordinates
    sections = np.arange(4 * ARM).repeat(len(xy))
    donor = sections // 2
    xx, yy = xy.T
    obs = pd.DataFrame(dict(patient=[f"P{i:02d}" for i in donor], condition=np.where(donor < ARM, "control", "case"),
                            x=np.tile(xx, 4*ARM), y=np.tile(yy, 4*ARM)))
    for k in (2, 4):
        ix = np.searchsorted(np.quantile(np.unique(xx), np.arange(1,k)/k), xx)
        iy = np.searchsorted(np.quantile(np.unique(yy), np.arange(1,k)/k), yy)
        obs[f"domain{k*k}"] = np.tile(k*ix+iy, 4*ARM)
    obs.to_csv(folder / "spots.csv",index=False)
    (folder / "genes.txt").write_text("\n".join(PANEL),encoding="utf-8")


def fit_batches(folder, rows, domains, cache, workers):
    manifests = []
    n_workers = min(workers, len(rows))
    if n_workers < 1:
        raise ValueError("At least one cohort and one R worker are required")
    for i in range(n_workers):
        part = folder / f"batch{i}.json"
        part.write_text(json.dumps(rows[i::n_workers]),encoding="utf-8")
        manifests.append(part)

    def run_batch(part):
        output = part.with_suffix(".out.json")
        run_r(ROOT / "scripts/run_matched_despace.R", folder, part, output,
              ",".join(map(str, domains)), cache, single_thread=True)
        return json.loads(output.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        batches = list(pool.map(run_batch, manifests))
    r_rows = {r["file"]:r for b in batches for r in b["results"]}
    if set(r_rows) != {r["file"] for r in rows}:
        raise ValueError("Incomplete R results")
    for row in rows:
        result = r_rows[row["file"]]
        if result["sha256"] != row["sha256"] or set(result["p"]) != set(map(str, domains)):
            raise ValueError("Input provenance or domain count mismatch")
        row["despace_p"] = result["p"]
        row["r_sha256"] = result["sha256"]
        (folder / row.pop("file")).unlink()
    return batches[0]["r_version"], batches[0]["version"]


def main(reps=100, workers=1):
    started = time.perf_counter()
    r_script = ROOT / "scripts/run_matched_despace.R"
    # Small completed fits survive interruption. Bind them to the precise R code,
    # package version, design rows and count-file digest; drop them after publication.
    cache_id = hashlib.sha256(r_script.read_bytes()).hexdigest()[:16]
    work = ROOT / "data/derived"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="physwave-matched-", dir=work) as tmp:
        folder = Path(tmp)
        write_design(folder)
        design_id = hashlib.sha256((folder / "spots.csv").read_bytes() + (folder / "genes.txt").read_bytes()).hexdigest()[:16]
        cache = ROOT / "data/derived" / f"physwave-fit-cache-{cache_id}-{design_id}"
        cache.mkdir(exist_ok=True)
        pristine = {}
        # One folder holds one scenario at a time. R verifies the input file SHA-256.
        for scenario, effect in CASES_WITH_CONTROL:
            print(f"{scenario}: preparing {reps} cohorts", flush=True)
            with threadpool_limits(limits=1):
                rows = [prepare_cohort(folder, scenario, effect, rep) for rep in range(reps)]
            by_domain = [4, 16] if scenario in (*SCENARIOS[2:], POSITIVE) else [4]
            r_version, despace_version = fit_batches(folder, rows, by_domain, cache, workers)
            pristine[scenario] = rows
            print(f"{scenario}: {reps} paired fits verified", flush=True)
    summary = summarize_cohorts(pristine, reps)
    out = dict(seed=SEED, cohorts_per_scenario=reps, tested_genes=GENES, total_genes=len(PANEL),
               r_version=r_version, despace_version=despace_version,
               design="10+10 patients with two sections each. Both methods use identical integer counts for 12 test and 188 background genes. BH over the same 12 prespecified genes. PhysWave uses measured log1p(CP10K), supplied mixture and the predefined collar for boundary redistribution. DESpace2 uses default TMM/QLF with shared spatial quadrants; 16 domains fitted in all three spatial alternatives.",
               bh_rule="Inclusive BH step-up at q=0.05 on the 12 prespecified genes: p_(r) <= r/(20*m).",
               summary=summary, cohorts=pristine, wall_seconds=round(time.perf_counter()-started,2))
    OUT.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    # Each file is named for a count matrix verified above.
    for rows in pristine.values():
        for row in rows:
            (cache / (row["sha256"] + ".json")).unlink(missing_ok=True)
    if not any(cache.iterdir()):
        cache.rmdir()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
