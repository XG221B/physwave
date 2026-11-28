"""Export exact band, omnibus and fine-minus-coarse tests for every paired lung gene."""
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits

from physwave import paired_sign_flip_test

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    summary = json.loads((RESULTS / "v2_cohort5_gse307534_summary.json").read_bytes())
    source = summary["per_gene_table"]
    with np.load(RESULTS / "v2_cohort5_paired_effects.npz") as archive:
        differences = archive["differences"]
        genes = archive["genes"]
        np.testing.assert_array_equal(genes, [row["gene"] for row in source])
        np.testing.assert_array_equal(archive["wavelengths_um"], [250, 600, 1400])
    fc = differences[:, :, 0] - differences[:, :, 2]
    with threadpool_limits(limits=1):
        bands = paired_sign_flip_test(differences)
        contrast = paired_sign_flip_test(fc[:, :, None])
    assert bands["exact"] and contrast["exact"]
    omni = bands["p_omnibus"]
    q = false_discovery_control(omni)
    np.testing.assert_array_equal(omni, [row["p_rand"] for row in source])
    np.testing.assert_allclose(q, [row["q_rand"] for row in source], rtol=0, atol=1e-14)
    table = {"gene": genes, "p_omnibus": omni, "q_omnibus": q}
    means = differences.mean(axis=0)
    for k, wavelength in enumerate((250, 600, 1400)):
        p = bands["p_band"][:, k]
        table.update({f"mean_{wavelength}": means[:, k], f"t_{wavelength}": bands["t"][:, k],
                      f"p_{wavelength}": p, f"q_{wavelength}": false_discovery_control(p)})
    p = contrast["p_omnibus"]
    table.update(mean_250_minus_1400=fc.mean(axis=0), t_250_minus_1400=contrast["t"][:, 0],
                 p_250_minus_1400=p, q_250_minus_1400=false_discovery_control(p))
    out = RESULTS / "v2_cohort5_paired_gene_tests.tsv"
    with tempfile.TemporaryDirectory(prefix=".physwave-lung-table-", dir=RESULTS) as tmp:
        ready = Path(tmp) / out.name
        pd.DataFrame(table).to_csv(ready, sep="\t", index=False, lineterminator="\n", float_format="%.17g")
        ready.replace(out)
    print(f"Wrote all {len(genes)} paired lung genes to {out.name}")


if __name__ == "__main__":
    main()
