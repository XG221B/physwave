"""Independent operator fixtures and a disk-to-JSON cohort round trip."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

import physwave as pw


def fixture():
    rng = np.random.default_rng(51)
    n = 20
    xy = np.column_stack((np.arange(n), np.zeros(n)))
    mesh = pw.finite_volume_mesh(xy, rng.uniform(.5, 1.5, n),
                                 np.column_stack((np.arange(n-1), np.arange(1, n))),
                                 rng.uniform(.8, 1.1, n-1), pitch=1)
    c = rng.dirichlet([2, 3, 4], n)
    y = rng.normal(size=(n, 5))
    a = ad.AnnData(y, obsm={"spatial": xy, "composition": c}, uns={"spatial_unit": "um"})
    a.obs["patient_id"], a.obs["section_id"], a.obs["exposure"] = "p", "s", 1.
    return a, mesh, c, rng


def section(a, mesh, **kwargs):
    collar = np.arange(a.n_obs) < 3
    return pw.analyze_section(a, [3, 7], counts=False, reference="none", mesh=mesh,
                              collar=collar, interior=~collar, boundary_reference=False, **kwargs)


def test_signed_endpoints_invariant_to_composition_and_raw_mode():
    a, mesh, c, rng = fixture()
    first = section(a, mesh)
    raw = section(a, mesh, nugget_power=None)
    assert "debiased" not in raw
    assert_allclose(first.adjusted, raw.adjusted)
    assert_allclose(first.boundary, raw.boundary)
    assert_allclose(first.total, first.composition+first.adjusted)
    a.X += c @ rng.normal(size=(3, a.n_vars))
    changed = section(a, mesh)
    for key in ["debiased", "boundary_debiased", "nugget_energy", "nugget_variance"]:
        assert_allclose(changed[key], first[key], atol=1e-12, rtol=0)


@pytest.mark.parametrize("trace_options", [{}, {"small_n": 0}, {"mode": "auto", "max_colors": 1, "probes": 23},
                                           {"mode": "hutch++", "probes": 18}])
def test_joint_recurrence_actual_sparse_products(monkeypatch, trace_options):
    a, mesh, _, _ = fixture()
    calls = []
    original = sparse.csr_matrix.__matmul__

    def counted(self, rhs):
        if isinstance(rhs, np.ndarray):
            calls.append(rhs.shape)
        return original(self, rhs)

    monkeypatch.setattr(sparse.csr_matrix, "__matmul__", counted)
    section(a, mesh, nugget_power=None, block_size=2, trace_options=trace_options)
    baseline = calls.copy()
    calls.clear()
    section(a, mesh, nugget_power=2, block_size=2, trace_options=trace_options)
    assert baseline and calls == baseline


@pytest.mark.parametrize("power", [1, 2, 4])
def test_white_noise_expectation_and_nugget_df_against_dense_operators(power):
    a, mesh, c, _ = fixture()
    n = a.n_obs
    # The coordinate-axis ensemble has second moment I, integrating every
    # white-noise quadratic-form expectation exactly without a Monte Carlo tolerance.
    a = ad.AnnData(np.sqrt(n)*np.eye(n), obs=a.obs, obsm=a.obsm, uns=a.uns)
    table = section(a, mesh, nugget_power=power, trace_options={"small_n": 0, "block_size": 3})
    bank = pw.filter_bank(mesh, [3, 7], nugget_power=power)
    bound = bank[-1].polynomial.bound
    hf = np.linalg.matrix_power(mesh.L.toarray()/bound, power)*bank[-1].mass_factor.T
    assert_allclose(bank[-1].apply(np.eye(n)), hf, atol=1e-14)
    def residual(f):
        fc = f @ (c-c[0])
        return f-fc @ np.linalg.pinv(fc, rcond=1e-10) @ f
    r = residual(hf)
    b = r.T @ r
    for f in bank[:-1]:
        rows = table[table.wavelength.eq(f.polynomial.wavelength)]
        r = residual(f.apply(np.eye(n)))
        weights = mesh.area*np.where(np.arange(n)<3, 1/mesh.areas[:3].sum(), -1/mesh.areas[3:].sum())
        for key, gram in [("debiased", r.T @ r), ("boundary_debiased", r.T @ (weights[:, None]*r))]:
            expected = gram - b*(np.trace(gram)/np.trace(b))
            assert_allclose(rows[key], n*np.diag(expected), atol=5e-13, rtol=0)
            assert abs(rows[key].mean()) < 1e-13
        assert_allclose(rows.nugget_variance.mean(), 1, atol=1e-13)
        assert_allclose(rows.nugget_effective_df, np.trace(b)**2/np.sum(b*b), atol=1e-12)


def test_saturated_and_cohort_power_selection():
    a, mesh, _, _ = fixture()
    a.obsm["composition"] = np.eye(a.n_obs)
    table = section(a, mesh)
    assert table.debiased.isna().all() and table.nugget_status.eq("not_estimable").all()
    a, mesh, _, _ = fixture()
    a.obs["group"] = 0
    table = section(a, mesh)
    cohort = pd.concat([table.assign(patient_id=i, group=i % 2) for i in range(4)])
    for power, endpoint in [(None, "adjusted"), (2, "debiased")]:
        assert endpoint in pw.analyze_cohort(cohort, nugget_power=power)["patients"]
    with pytest.raises(ValueError, match="powers disagree"):
        pw.analyze_cohort(cohort, nugget_power=4)
    with pytest.raises(ValueError, match="positive integer"):
        section(a, mesh, nugget_power=0)


def test_real_cohort_cli_roundtrip():
    rng = np.random.default_rng(32)
    root = Path(__file__).resolve().parents[1]
    script = root/"scripts"/"run_real_cohort.py"
    help_text = subprocess.check_output([sys.executable, "-B", str(script), "--help"], text=True)
    assert "--composition-key" in help_text
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        input_sections = []
        for i in range(5):
            pid = min(i, 3)
            is_tile = i == 4
            r, col = np.indices((6, 7)).reshape(2, -1)
            xy = np.column_stack((col+(r % 2)*.5, r*np.sqrt(3)/2))*10
            obs = pd.DataFrame(dict(donor=str(pid), slide=f"s{i}", diagnosis="AD" if pid >= 2 else "Control",
                                    collar=col < 2), index=[f"site{k}" for k in range(len(r))])
            if not is_tile:
                obs["array_row"], obs["array_col"] = r, 2*col+r % 2
            panel = ["a", "b", "c", "d"] if i != 0 else ["b", "c", "d"]
            counts = sparse.csr_matrix(rng.poisson(10, (len(r), len(panel))))
            a = ad.AnnData(counts.astype(float).log1p(), obs=obs, var=pd.DataFrame(index=panel),
                           obsm={"spatial": xy}, uns={"spatial_units": {"obsm_spatial_units": "micrometres"}},
                           layers={"counts": counts})
            if i == 1:
                a.obs["ct_a"] = (col < 2).astype(float)
                a.obs["ct_b"] = (col >= 2).astype(float)
            elif not is_tile:
                a.obsm["composition"] = rng.dirichlet([2, 2], len(r))
            a.write_h5ad(directory/f"{i}.h5ad")
            input_sections.append(a)
        merged = ad.concat(input_sections, join="outer", index_unique="-", fill_value=0)
        merged.write_h5ad(directory/"fixture_cohort.h5ad")
        report_path, view_path = directory/"report.json", directory/"view.json"
        args = [sys.executable, "-B", str(script), "--input-dir", folder, "--cohort-name", "fixture",
                "--condition-col", "diagnosis", "--case-label", "AD", "--ctrl-label", "Control",
                "--patient-col", "donor", "--section-col", "slide", "--boundary-col", "collar",
                "--tile-size-um", "10", "--wavelengths", "15", "30", "50", "--fine-wavelengths", "30",
                "--composition-components", "2", "--out-json", str(report_path), "--explorer-json", str(view_path)]
        subprocess.run(args, check=True)
        report, view = [json.loads(p.read_text("utf8")) for p in [report_path, view_path]]
        assert view["cohort_name"] == "fixture" and view["n_patients_case"] == view["n_patients_ctrl"] == 2
        assert len(report["sections"]) == 5
        assert {s["composition"] for s in report["sections"]} == {"composition", "ct_*", "marker_free_nmf_proxy"}
        assert {s["mesh"] for s in report["sections"]} == {"visium", "tiles"}
        assert all(s["assay_layer"] == "counts" for s in report["sections"])
        assert not any(x["section_id"] == "s0" and x["gene"] == "a" for x in report["section_endpoints"])
        assert set(report["methods"]) == {"raw", "nugget_p2"}
        for output in report["methods"].values():
            assert set(output) == {"boundary", "energy"}
            for channel in output.values():
                assert channel["omnibus_wavelengths"] == [30, 50]
                row = next(x for x in channel["omnibus"] if x["gene"] == "b")
                assert row["exact"] and row["assignments"] == 6 and row["n_case"] == row["n_ctrl"] == 2
                row = next(x for x in channel["bands"] if x["wavelength"] == 30 and x["gene"] == "b")
                assert 0 <= row["eb_bh"] <= 1
                assert all(x["p"] is None for x in channel["bands"] if x["wavelength"] == 15)
                assert len(channel["fine_vs_coarse"]) == 4
        feature = next(f for f in view["features"] if f["feature"] == "b")
        assert len(feature["patient_values"]["case"]) == 2 and feature["boundary_d"] is not None
        assert feature["fdr"] is not None and feature["fine_vs_coarse"] is not None
        peak = feature["peak_wavelength_um"]
        raw = [x for x in report["section_endpoints"] if x["gene"] == "b" and x["wavelength"] == peak]
        means = pd.DataFrame(raw).groupby(["group", "patient_id"]).debiased.mean().groupby("group").mean()
        assert_allclose(feature["delta_e_adj"], means[1]-means[0])
        # A combined-only file can declare measured genes for each section,
        # even after an upstream outer join has filled the missing entries with 0.
        pooled = directory/"pooled"
        pooled.mkdir()
        merged = ad.concat([input_sections[0], input_sections[2], input_sections[3]], join="outer",
                           index_unique="-", fill_value=0)
        merged.uns["measured_genes_by_section"] = {f"s{i}": input_sections[i].var_names.to_numpy(dtype=str)
                                                   for i in (0, 2, 3)}
        merged.uns["spatial_units"] = {"obsm_spatial_units": "micrometres"}
        merged.write_h5ad(pooled/"only.h5ad")
        args[args.index("--input-dir")+1] = str(pooled)
        subprocess.run(args, check=True)
        report = json.loads(report_path.read_text("utf8"))
        assert not any(x["section_id"] == "s0" and x["gene"] == "a" for x in report["section_endpoints"])
        assert all(x["p"] is None for x in report["methods"]["nugget_p2"]["energy"]["omnibus"])
    assert not directory.exists()
