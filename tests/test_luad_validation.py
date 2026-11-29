"""Patient weights, centre confounding, exact tests and source-coordinate checks."""
import io
from itertools import combinations
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from luad_validation_statistics import paired, patient_stages, unpaired
from stage_luad_validation import extract_inputs, peng_sections, takano_sections
from _visium_geometry import calibrate_registered_positions
from verify_and_stage_cohorts import positions_to_microns


def test_registered_visium_uses_lattice_pitch_across_rotations_and_display_diameters():
    r, c = np.indices((5, 4))
    r, c = r.ravel(), 2*c.ravel() + r.ravel()%2
    microns = np.column_stack((50*c, 50*np.sqrt(3)*r))
    angle = .43
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    px = (microns @ rotation + [320., 170.]) / .45
    pos = pd.DataFrame(dict(array_row=r, array_col=c,
                            pxl_col_in_fullres=px[:,0], pxl_row_in_fullres=px[:,1]))
    for display_diameter in (55/.45, 68/.45):
        xy, info = positions_to_microns(pos, {"spot_diameter_fullres": display_diameter})
        np.testing.assert_allclose(xy, px*.45)
        assert info["microns_per_pixel"] == pytest.approx(.45)
        assert info["nominal_pitch_um"] == 100 and info["spot_footprint_um"] == 55
        assert info["neighbor_edges"] == 43


def test_visium_calibration_rejects_spots_separated_by_missing_array_sites():
    pos = pd.DataFrame(dict(array_row=[0, 0], array_col=[0, 4], x=[0, 20], y=[0, 0]))
    with pytest.raises(ValueError, match="adjacent"):
        calibrate_registered_positions(pos, "x", "y")


def test_repeat_sections_have_one_patient_vote_and_ineligible_sections_drop():
    rows = []
    for p, condition, fine, coarse in [
        ("P1", "A", 0, 0), ("P1", "B", 1, 2), ("P1", "B", 1, 4),
        ("P2", "A", 0, 1), ("P2", "B", 1, 6), ("P3", "A", 0, 0)]:
        rows.append(dict(patient=p, stage=condition, centre="X", ineligible_wavelengths=[],
                         area_mm2=2, energy={"POSTN": [fine, 0, coarse]}))
    rows.append(dict(rows[0], ineligible_wavelengths=[1400], energy={"POSTN": [0, 0, 99]}))
    stages = patient_stages(rows, ["POSTN"])
    stats, donors, _ = paired(stages, ["POSTN"], "A", "B")
    assert donors == ["P1", "P2"] and stats["unpaired_or_ineligible_patients"] == ["P3"]
    assert stats["postn"]["coarse_minus_fine"] == 3
    assert stats["postn"]["leave_one_out_range"] == [2., 4.]
    assert stats["postn"]["exact_p"] == .5
    assert stats["postn"]["area_log_ratio_spearman"] is None


def test_independent_labels_move_whole_patients_across_all_twelve_genes():
    rng = np.random.default_rng(734)
    x = rng.normal(size=(6, 13, 3))
    x[:, 2, :] = x[:, 1, :]  # tied genes and one constant endpoint
    x[:, 4, 0] = 0
    names = ["POSTN", *[f"g{i}" for i in range(12)]]
    patients = {(str(i), "A" if i < 2 else "B"): {"energy": v, "centre": "X"} for i, v in enumerate(x)}
    result = unpaired(patients, names, "A", "B", same_centre=True)
    sd = x[:, 1:, :].std(axis=0, ddof=1)
    scores = []
    for pair in combinations(range(6), 2):
        a = np.isin(np.arange(6), pair)
        delta = x[~a].mean(axis=0) - x[a].mean(axis=0)
        scaled = np.divide(delta[1:], sd, out=np.zeros_like(sd), where=sd > 0)
        scores.append(np.r_[abs(delta[0, 2] - delta[0, 0]), abs(scaled).max(axis=1)])
    p = (np.asarray(scores) >= scores[0] - 1e-12).mean(0)
    assert result["allocations"] == 15 and result["postn"]["exact_p"] == p[0]
    np.testing.assert_array_equal([result["omnibus_family"][g]["p"] for g in names[1:]], p[1:])
    np.testing.assert_allclose([result["omnibus_family"][g]["q"] for g in names[1:]],
                               false_discovery_control(p[1:]))
    for (p, stage), row in patients.items():
        row["centre"] = stage
    result = unpaired(patients, names, "A", "B", same_centre=False)
    assert "exact_p" not in result["postn"] and "omnibus_family" not in result
    patients["0", "B"] = patients["5", "B"]
    with pytest.raises(ValueError, match="disjoint"):
        unpaired(patients, names, "A", "B", same_centre=False)


def test_validation_designs_and_disjoint_patient_ids():
    import json
    root = Path(__file__).resolve().parents[1]
    discovery = json.loads((root / "results/v2_cohort5_gse307534_manifest.json").read_bytes())
    held = list(peng_sections())
    assert {r["patient"] for r in held}.isdisjoint(r["patient_id"] for r in discovery["sections"])
    assert len({r["section"] for r in held}) == 8
    assert all({r["stage"] for r in held if r["patient"] == p} == {"MIA", "IAC"}
               for p in ("P10", "P13", "P15", "P18"))
    japan = list(takano_sections())
    assert len(japan) == len({r["section"] for r in japan}) == 36
    assert {stage: len({r["patient"] for r in japan if r["stage"] == stage})
            for stage in ("IAC", "AIS", "MIA")} == {"IAC": 8, "AIS": 9, "MIA": 13}


def test_fixed_disk_stays_inside_measured_hex_lattice_with_a_hole():
    import physwave as pw
    from run_luad_footprint import interior_disk
    r, c = np.indices((16, 20)).reshape(2, -1)
    keep = (r != 8) | (c != 5)
    r, c = r[keep], c[keep]
    xy = np.column_stack((c + .5*(r % 2), r*np.sqrt(3)/2))
    from scipy.spatial import cKDTree
    edges = cKDTree(xy).query_pairs(1.01, output_type="ndarray")
    mesh = pw.finite_volume_mesh(xy, np.ones(len(r)), edges, np.ones(len(edges)), pitch=1)
    center, depth, ids = interior_disk(mesh, 3)
    assert depth >= 3 and len(ids) > 20
    assert np.linalg.norm(xy[center] - [5, 8*np.sqrt(3)/2]) > 3
    distances = np.linalg.norm(xy - xy[center], axis=1)
    np.testing.assert_array_equal(ids, np.flatnonzero(distances <= 3))
    assert len(interior_disk(mesh, depth + .01)[2]) == 0


def test_nmf_sensitivity_excludes_all_targets_from_fit_but_measures_postn(tmp_path, monkeypatch):
    import pandas as pd
    from scipy import sparse
    import physwave as pw
    import run_luad_validation as analysis
    names = ["POSTN", *[f"G{i}" for i in range(12)]]
    panel = sorted(names + ["control1", "control2", "control3"])
    mesh = pw.grid_mesh(np.ones((5, 5)), 100.)
    x = np.random.default_rng(289).poisson(3, (25, len(panel)))
    log = np.log1p(10000*x/x.sum(1)[:, None])
    item = dict(mesh=mesh, pitch_um=100., calibration={"nominal_pitch_um": 100.},
                xy_um=mesh.coordinates, genes=panel,
                X=sparse.csr_matrix(x), lib=x.sum(1))
    monkeypatch.setattr(analysis, "load_section_raw", lambda *args, **kwargs: item)
    fits = []
    def observe(fit, **opts):
        fits.append(fit.copy())
        return np.ones((len(fit), 1))
    monkeypatch.setattr(analysis, "make_nmf_basis", observe)
    def readout(adata, waves, **opts):
        return pd.DataFrame([dict(gene=g, wavelength=w, debiased=0., eligible=True)
                             for g in adata.var_names for w in waves])
    monkeypatch.setattr(analysis.pw, "analyze_section", readout)
    record = dict(section="slide", patient="P", stage="IAC", centre="X", lesion="LUAD")
    row = analysis.measure((tmp_path, record, panel, names, True))
    np.testing.assert_allclose(fits[0], log)
    np.testing.assert_allclose(fits[1], log[:, [panel.index(g) for g in ("control1", "control2", "control3")]])
    assert len(row["energy"]) == 13 and row["postn_without_targets"] == [0., 0., 0.]


@pytest.mark.parametrize("disagree", [False, True])
def test_staging_accepts_equivalent_coordinate_formats_only(tmp_path, disagree):
    entries = {f"filtered_feature_bc_matrix/{name}": b"x" for name in
               ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")}
    entries.update({"spatial/scalefactors_json.json": b"{}",
                    "spatial/tissue_positions.csv": b"barcode,in_tissue\nspot,1\n",
                    "spatial/tissue_positions_list.csv": b"spot,0\n" if disagree else b"spot,1\n"})
    archive = tmp_path / "slide.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        for name, content in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            out.addfile(member, io.BytesIO(content))
    if disagree:
        with pytest.raises(ValueError, match="disagree"):
            extract_inputs(archive, tmp_path)
    else:
        inputs = extract_inputs(archive, tmp_path)
        assert inputs["positions.csv"]["member"] == "spatial/tissue_positions.csv"
        assert (tmp_path / "positions.csv").read_bytes() == entries["spatial/tissue_positions.csv"]
