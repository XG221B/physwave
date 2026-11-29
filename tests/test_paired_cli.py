"""End-to-end paired AnnData analysis with repeated sections, missing stages and panels."""
from itertools import product
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_real_cohort import main


def test_paired_cli_uses_one_contrast_per_complete_patient(tmp_path):
    rng = np.random.default_rng(42)
    rr, cc = np.indices((6, 7)).reshape(2, -1)
    xy = np.column_stack((cc + (rr % 2) / 2, rr * np.sqrt(3) / 2)) * 10
    rows = [(str(i), stage) for i in range(4) for stage in ("A", "B")] + [("1", "B"), ("4", "A")]
    adatas = []
    for j, (p, stage) in enumerate(rows):
        names = ["X"] if (p, stage) == ("2", "A") else ["X", "Y"]
        obs = pd.DataFrame(dict(patient_id=p, section_id=f"s{j}", condition=stage, cell_type="tissue",
                                array_row=rr, array_col=2*cc+rr % 2), index=[str(k) for k in range(len(rr))])
        a = ad.AnnData(rng.poisson(8, (len(rr), len(names))).astype(float), obs=obs,
                       var=pd.DataFrame(index=names), obsm={"spatial": xy}, uns={"spatial_unit": "um"})
        a.write_h5ad(tmp_path / f"{j}.h5ad")
        adatas.append(a)
    ad.concat(adatas, join="outer", index_unique="-").write_h5ad(tmp_path / "test_cohort.h5ad")
    report, view = [tmp_path / (s + ".json") for s in ("r", "v")]
    args = ["--input-dir", str(tmp_path), "--cohort-name", "paired", "--case-label", "B", "--ctrl-label", "A",
            "--wavelengths", "30", "50", "--composition-key", "cell_type", "--assay", "linear",
            "--out-json", str(report), "--explorer-json", str(view)]
    with pytest.raises(ValueError, match="inconsistent condition"):
        main(args)
    main(args + ["--paired"])
    data, display = [json.loads(path.read_bytes()) for path in (report, view)]
    assert data["single_condition_patients"] == ["4"] and data["n_paired_patients"] == 4
    assert len(data["sections"]) == len(rows)
    assert display["n_paired_patients"] == 4
    endpoints = pd.DataFrame(data["section_endpoints"])
    results = data["methods"]["nugget_p2"]["energy"]
    for gene, n in [("X", 4), ("Y", 3)]:
        cells = endpoints[endpoints.gene == gene].groupby(["patient_id", "group", "wavelength"]).debiased.mean()
        stages = cells.unstack("group")
        delta = (stages[1] - stages[0]).unstack().dropna()
        z = delta.to_numpy()
        signs = np.array(list(product([1, -1], repeat=n)))
        signed = signs[:, :, None] * z
        t = np.abs(signed.mean(1) / (signed.std(1, ddof=1) / np.sqrt(n)))
        probs = (t >= t[0] - 1e-10).mean(0)
        hit = next(r for r in results["omnibus"] if r["gene"] == gene)
        assert hit["assignments"] == 2**(n-1) and hit["n_case"] == hit["n_ctrl"] == n
        assert hit["p"] == np.mean(t.max(1) >= t[0].max() - 1e-10)
        bands = [r for r in results["bands"] if r["gene"] == gene]
        np.testing.assert_allclose([r["effect"] for r in bands], z.mean(0))
        np.testing.assert_array_equal([r["p"] for r in bands], probs)
        fc = next(r for r in results["fine_vs_coarse"] if r["gene"] == gene)
        assert fc["effect"] == pytest.approx(z[:, 0].mean() - z[:, 1].mean())
        feature = next(r for r in display["features"] if r["feature"] == gene)
        strips = feature["patient_values"]
        np.testing.assert_allclose(np.subtract(strips["case"], strips["control"]),
                                   delta[feature["peak_wavelength_um"]].to_numpy())
