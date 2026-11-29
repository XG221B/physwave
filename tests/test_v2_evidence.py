"""The comparator must see the native assay, and pathway flips must keep donors intact."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sim_benchmark import EFFECTS, assay_fields, streams
from run_v2_despace2_full_ablation import ARM, NGENES, SCENARIOS, draw_counts, rates, simulate
from run_v2_cohort5_enrichment import paired_pathways


@pytest.mark.parametrize("scenario,effect", [("strict_null", 0), (SCENARIOS[2], 0.5)])
def test_shared_panel_reproduces_original_negative_binomial_assay(scenario, effect):
    rep = 9
    matrix, _, _, _ = draw_counts(scenario, effect, rep)
    keys = (1, ARM, rep) if scenario == "strict_null" else (
        2, ARM, SCENARIOS.index(scenario), EFFECTS.index(effect), rep)
    field, nb, poisson, exp_rng, *_ = streams(*keys)
    rate, _, _ = simulate(field, ARM, scenario, effect)
    native = next(values for assay, values, _ in assay_fields(rate, nb, poisson, exp_rng, False)
                  if assay == "nb_count")
    exposure = 20 * streams(*keys)[3].lognormal(0, 0.15, rate.shape[:2])
    np.testing.assert_array_equal(matrix[:, :, :NGENES] / exposure[..., None], native)
    assert matrix.shape[-1] == 200 and np.issubdtype(matrix.dtype, np.integer)


def test_pathway_test_matches_direct_joint_sign_flips():
    rng = np.random.default_rng(346)
    x = rng.normal(size=(7, 5, 3))
    x[:, 1, :] = x[:, 0, :]
    x[:, 0, 1] = 0
    genes = np.array(list("ABCDE"))
    sets = {"two": {"A", "B"}, "three": {"B", "C", "E"}}
    rows = paired_pathways(x, genes, sets, min_members=2)
    signs = np.array(list(product((-1, 1), repeat=len(x))))
    for row in rows:
        values = x[:, np.isin(genes, list(sets[row["pathway"]])), :]
        norm = np.linalg.norm(values, axis=0)
        norm[norm == 0] = 1
        scores = (np.einsum("pi,igb->pgb", signs, values / norm) ** 2).mean(axis=(1, 2))
        assert row["statistic"] == pytest.approx(scores[-1])
        assert row["p"] == np.mean(scores >= scores[-1] - 1e-12)


def test_matched_bh_includes_a_discrete_p_exactly_on_the_rank_cutoff():
    p = np.array([.0005, .0055, .0125] + [.5]*9)
    assert rates(p, np.arange(12) < 4, signal=True)["bh"] == 3/4


def test_timing_export_uses_library_totals_from_before_gene_selection(tmp_path, monkeypatch):
    from inspect import signature
    import anndata as ad
    import pandas as pd
    from scipy import io, sparse
    import run_v2_r_sota_benchmark as benchmark

    ready = tmp_path / "data/derived/GSE220442_ready"
    ready.mkdir(parents=True)
    results = tmp_path / "results"
    results.mkdir()
    genes = ["A", "B"]
    bands = [{"gene": g} for g in genes]
    (results / "ad_gse220442_physwave.json").write_text(
        json.dumps({"methods":{"nugget_p2":{"energy":{"bands":bands}}}}))
    counts = np.array([[8, 3], [1, 12], [7, 1]])
    full_library = np.array([90., 15., 37.])
    obs = pd.DataFrame(dict(section_id="GSE220442_1_1", patient_id="P1", condition="control",
                            layer="cortex", array_row=[0, 1, 2], array_col=[2, 3, 4],
                            total_counts=full_library), index=["s1", "s2", "s3"])
    field = sparse.csr_matrix(counts)
    data = ad.AnnData(field, obs=obs, var=pd.DataFrame(index=genes), layers={"counts":field.copy()},
                      obsm={"spatial":obs[["array_col","array_row"]].to_numpy()})
    data.write_h5ad(ready / "GSE220442_1_1.h5ad")
    monkeypatch.setattr(benchmark,"ROOT",tmp_path)
    benchmark.export_ad_visium(tmp_path)
    directory = tmp_path / "ad_nnsvg_sec"
    order = [genes.index(g) for g in (directory/"genes.tsv").read_text().splitlines()]
    read_options = {"spmatrix": False} if "spmatrix" in signature(io.mmread).parameters else {}
    exported = io.mmread(directory/"counts.mtx", **read_options).toarray().T
    np.testing.assert_allclose(exported, np.log1p(counts * 1e4/full_library[:,None])[:,order])
