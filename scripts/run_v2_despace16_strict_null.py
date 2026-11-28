"""Measure 16-domain calibration on the 100 existing global-null cohorts."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from run_v2_despace2_full_ablation import OUT as PRIMARY
from run_v2_despace2_full_ablation import fit_batches, prepare_cohort, rates, write_design

OUTPUT = PRIMARY.with_name("v2_despace16_strict_null.json")


def summarize(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (100, 12) or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Expected 100 complete 12-gene null cohorts")
    calls = [rates(row, np.ones(12, dtype=bool), signal=False) for row in p]
    count = sum(entry["fdp"] == 1 for entry in calls)
    lo, hi = binomtest(count, len(calls)).proportion_ci(method="wilson")
    return {"nominal_gene_call_rate": float((p <= .05).mean()),
            "cohorts_with_any_bh_call": count, "fraction_with_any_bh_call": count / len(calls),
            "cohort_fraction_wilson95": [float(lo), float(hi)]}


def main(workers):
    primary = json.loads(PRIMARY.read_bytes())
    originals = sorted(primary["cohorts"]["strict_null"], key=lambda row: row["replicate"])
    if [row["replicate"] for row in originals] != list(range(100)):
        raise ValueError("Expected the 100 original strict-null replicates")
    with tempfile.TemporaryDirectory(prefix=".physwave-null16-", dir=OUTPUT.parent) as tmp:
        folder = Path(tmp)
        write_design(folder)
        cache = folder / "cache"
        cache.mkdir()
        with threadpool_limits(limits=1):
            rows = [prepare_cohort(folder, "strict_null", 0, rep) for rep in range(len(originals))]
        for row, original in zip(rows, originals):
            if row["sha256"] != original["sha256"] or row["physwave_p"] != original["physwave_p"]:
                raise ValueError("Reconstruction differs from the original matched experiment")
        print(f"Matched {len(rows)} input hashes and all PhysWave p-values; fitting 16 shared domains.", flush=True)
        rv, ver = fit_batches(folder, rows, [16], cache, workers)
        if (rv, ver) != (primary["r_version"], primary["despace_version"]):
            raise ValueError("R or DESpace version differs from the original fits")
        methods = {"physwave": [r["physwave_p"] for r in originals],
                   "despace4": [r["despace_p"]["4"] for r in originals],
                   "despace16": [r["despace_p"]["16"] for r in rows]}
        result = {
            "primary": PRIMARY.name, "scenario": "strict_null", "r_version": rv, "despace_version": ver,
            "design": "Post-review sensitivity analysis on the existing 100 global-null count matrices. "
                      "Twelve null test genes per cohort; inclusive BH at 5%. No new cohorts. "
                      "PhysWave and four-domain probabilities come from the original matched benchmark.",
            "summary": {key: summarize(values) for key, values in methods.items()},
            "cohorts": [{"replicate": r["replicate"], "sha256": r["sha256"], "r_sha256": r["r_sha256"],
                         "despace16_p": r["despace_p"]["16"]} for r in rows],
        }
        verified = folder / OUTPUT.name
        verified.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        verified.replace(OUTPUT)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    main(parser.parse_args().workers)
