"""Run Phase 3 from individual, read-only section H5ADs. One process per cohort."""
import argparse
import itertools
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import anndata as ad
import h5py
import numpy as np
import orjson
import pandas as pd
import psutil
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import physwave as pw
from run_real_cohort import inference, explorer

SEED = 20261124
A, B, C = "GSE348499", "STDS0000056", "GSE346380"
CONFIG = {
    A: ("xenium_gse348499", "pCR", "RD", 12, 2000, 50., [150., 400., 1000.]),
    B: ("stereoseq_stds0000056", "15DPI", "2DPI", 6, 2000, 50., [150., 400., 1000.]),
    C: ("cosmx_gse346380", "LUAD", "Normal", 6, 1500, 30., [100., 250., 600.]),
}
KEY = set("EPCAM KRT8 KRT18 KRT19 ESR1 PGR ERBB2 CD3D CD3E CD8A CD4 FOXP3 CD79A MS4A1 MZB1 CD68 CD163 C1QA CXCL9 CXCL10 CXCL13 CCL5 IFNG GZMB PRF1 PDCD1 CD274 LAG3 TIGIT COL1A1 COL1A2 FAP ACTA2 PECAM1 VWF VEGFA MKI67 TOP2A SPP1 APOE HLA-DRA B2M".split())
MARKERS = {
    "Tumor/Epithelial": ["EPCAM","KRT8","KRT18","KRT19"],
    "T/NK": ["CD3D","CD3E","CD8A","CD4","NKG7","GNLY"],
    "B/Plasma": ["CD79A","MS4A1","MZB1","JCHAIN"],
    "Myeloid": ["CD68","CD163","C1QA","LST1","TYROBP"],
    "Fibroblast/CAF": ["COL1A1","COL1A2","FAP","DCN","LUM"],
    "Endothelial": ["PECAM1","VWF","CDH5","CLDN5"],
}
CONTROL = r"(?i)^(?:negcontrol|negative|blank|deprecated|unassigned|intergenic|antisense|systemcontrol|genomiccontrol|codeword|poscontrol)"
PROVENANCE = {A: "author_clinical_response", B: "author_regeneration_timepoint",
              C: "marker_inferred_from_unannotated_GEO_merged_slide"}


def scan(paths):
    rows, meta, types = [], [], set()
    for path in paths:
        with h5py.File(path, "r") as h:
            var = ad.io.read_elem(h["var"])
            obs = ad.io.read_elem(h["obs"])
            if not var.index.is_unique:
                raise ValueError(f"Duplicate feature names in {path}")
            assay = h["layers/counts"]
            if assay.attrs["encoding-type"] != "csr_matrix":
                raise ValueError(f"Expected CSR counts in {path}")
            n, m = assay.attrs["shape"]
            assert (n, m) == (len(obs), len(var))
            detected = np.zeros(m, dtype=np.int64)
            for i in range(0, len(assay["data"]), 1_000_000):
                sl = slice(i, i + 1_000_000)
                v, col = assay["data"][sl], assay["indices"][sl]
                if not np.isfinite(v).all() or (v < 0).any() or (v != np.floor(v)).any():
                    raise ValueError(f"Invalid counts in {path}")
                detected += np.bincount(col[v > 0], minlength=m)
            assert np.all(detected <= n)
            keep = ~var.index.str.contains(CONTROL)
            if "feature_types" in var:
                keep &= var.feature_types.eq("Gene Expression").to_numpy()
            if "measured" in var:
                keep &= var.measured.to_numpy(bool)
            rows.append(pd.Series(detected[keep], index=var.index[keep]))
            fields = {}
            for col in ["patient_id", "section_id", "condition"]:
                assert obs[col].notna().all() and obs[col].nunique() == 1
                fields[col] = str(obs[col].iloc[0])
            if "cell_type" in obs:
                assert obs.cell_type.notna().all()
                types.update(obs.cell_type.unique().tolist())
            units = ad.io.read_elem(h["uns/spatial_units"])
            assert units["obsm_spatial_units"] == "micrometres"
            meta.append(dict(**fields, cells=int(n), biological_panel_size=int(keep.sum()),
                             file=path.name, coordinate_calibration=units["conversion"]))
    return pd.concat(rows, axis=1, join="inner").sort_index().T, meta, sorted(types)


def panel(det, sizes, target, required):
    freq = det.sum(axis=0) / sum(sizes)
    candidates = freq[freq >= .02].sort_values(ascending=False, kind="stable").index
    forced = sorted(required.intersection(det.columns))
    chosen = list(dict.fromkeys([*forced, *candidates]))[:target]
    if len(chosen) < target:
        raise ValueError(f"Only {len(chosen)} eligible genes including forced markers")
    return sorted(chosen)


def tile(path, common, features, size, types, epithelial_interface=False):
    with h5py.File(path, "r") as h:
        xy = h["obsm/spatial"][:].astype(float)
        assert np.isfinite(xy).all()
        origin = xy.min(axis=0)
        ij, codes = np.unique(np.floor((xy-origin)/size).astype(int), axis=0, return_inverse=True)
        xy = origin + (ij + .5)*size
        names = ad.io.read_elem(h["var"]).index
        keep = names.isin(common)
        positions = names.get_indexer(features)
        assert min(positions) >= 0
        assay = h["layers/counts"]
        epi_names = [g for g in MARKERS["Tumor/Epithelial"] if g in names] if epithelial_interface else []
        epi_pos = names.get_indexer(epi_names)
        epi_counts = np.zeros(len(ij), dtype=np.int64)
        pointers = assay["indptr"][:]
        counts = np.zeros((len(ij), len(features)), dtype=np.int64)
        libraries = np.zeros(len(ij), dtype=np.int64)
        for start in range(0, len(codes), 2048):
            stop = min(start+2048, len(codes))
            sl = slice(pointers[start], pointers[stop])
            x = sparse.csr_matrix((assay["data"][sl], assay["indices"][sl],
                                   pointers[start:stop+1]-pointers[start]), shape=(stop-start, len(names)))
            x.sum_duplicates()
            libs = np.asarray(x[:, keep].sum(axis=1)).ravel()
            group = codes[start:stop]
            np.add.at(libraries, group, libs.astype(np.int64))
            if epithelial_interface:
                assert "EPCAM" in epi_names
                transcripts = np.asarray(x[:, epi_pos].sum(axis=1)).ravel()
                np.add.at(epi_counts,group,transcripts.astype(np.int64))
            # Compress only occupied rows in this chunk before accumulation.
            u, inv = np.unique(group, return_inverse=True)
            membership = sparse.csr_matrix((np.ones(len(group), dtype=np.int64),
                                            (inv, np.arange(len(group)))), shape=(len(u), len(group)))
            accum = (membership @ x[:, positions]).tocoo()
            counts[u[accum.row], accum.col] += accum.data.astype(np.int64)
        sizes = np.bincount(codes)
        comp = None
        if types:
            labels = ad.io.read_elem(h["obs"])["cell_type"]
            ct = pd.Index(types).get_indexer(labels)
            assert min(ct) >= 0
            hist = np.bincount(codes*len(types)+ct, minlength=len(ij)*len(types)).reshape(len(ij), -1)
            assert np.array_equal(hist.sum(1), sizes)
            comp = hist/sizes[:, None]
        used = libraries > 0
        lost = dict(zero_library_tiles=int((~used).sum()), cells_on_zero_library_tiles=int(sizes[~used].sum()))
        regions = (None, None)
        if epithelial_interface:
            # Counts per cell have a defined denominator on every occupied tile.
            score = epi_counts/(len(epi_names)*sizes)
            lost["measured_boundary_markers"] = epi_names
            collar, interior, geometry = masks(xy, ij, score, size)
            regions = (collar[used], interior[used])
            lost.update(geometry, collar_positive_library_tiles=int(regions[0].sum()),
                        interior_positive_library_tiles=int(regions[1].sum()))
        if not used.all():
            xy, ij, counts, sizes, libraries = (v[used] for v in (xy, ij, counts, sizes, libraries))
            if comp is not None:
                comp = comp[used]
        return xy, counts, sizes, libraries, comp, lost, regions


def nmf_proxy(x, lib, rank):
    # Section-local: choose the same 256-variable-gene design regardless of any LOPO panel.
    variance = np.empty(x.shape[1])
    for j in range(0, x.shape[1], 64):
        sl = slice(j, j+64)
        variance[sl] = (x[:, sl]/lib[:, None]).var(0)
    order = np.argsort(-variance, kind="stable")[:256]
    z = x[:, order]/lib[:, None]
    z /= np.maximum(z.max(0), np.finfo(float).tiny)
    model = NMF(n_components=rank, init="nndsvda", random_state=SEED, max_iter=1000)
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always", ConvergenceWarning)
        weights = model.fit_transform(z)
    norm = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, norm, out=np.full_like(weights, 1/rank), where=norm>0), dict(
        nmf_iterations=model.n_iter_, nmf_convergence_warning=any(issubclass(e.category, ConvergenceWarning) for e in events))


def marker_design(x, lib, names):
    index = pd.Index(names)
    scores = []
    for group in MARKERS.values():
        ids = index.get_indexer(group)
        score = (x[:, ids[ids >= 0]] / lib[:, None]*1e4).mean(1)
        scores.append(score)
    scores = np.column_stack(scores)
    # Scale marker compartments to comparable magnitudes within each section.
    scores /= np.maximum(scores.mean(0), np.finfo(float).tiny)
    norm = scores.sum(1, keepdims=True)
    return np.divide(scores, norm, out=np.full_like(scores, 1/6), where=norm>0)


def masks(xy, ij, score, size):
    lookup = {tuple(pt): j for j, pt in enumerate(ij)}
    degree = np.zeros(len(ij), int)
    threshold = np.quantile(score, .75)
    high = score >= threshold
    faces = []
    # Distance to the shared edge segment, including its endpoints.
    for i, (x,y) in enumerate(ij):
        for direction in [(1,0), (0,1)]:
            j = lookup.get((x+direction[0], y+direction[1]))
            if j is None:
                continue
            degree[[i,j]] += 1
            if high[i] != high[j]:
                faces.append((xy[i]+xy[j])/2)
    if not faces:
        raise ValueError("No epithelial interface")
    # Tile centers project onto either the face midpoint or an endpoint on this grid.
    centers = np.asarray(faces)
    offsets = centers - xy[0]
    horizontal = np.isclose(offsets[:, 0]/size, np.rint(offsets[:, 0]/size))
    half = np.column_stack((horizontal, ~horizontal))*size/2
    points = np.concatenate([centers, centers-half, centers+half])
    collar = (cKDTree(points).query(xy)[0] <= 150.) & (degree == 4)
    inside = ~collar & (degree == 4)
    return collar, inside, dict(high_epithelial_tiles=int(high.sum()), epithelial_q75=float(threshold),
                                  edge_tiles=int((degree<4).sum()), collar_tiles=int(collar.sum()),
                                  interior_tiles=int(inside.sum()))

def section_pass(path, info, common, output_genes, args, ds, types, figure):
    # NMF nuisance fitting uses the common assay features independently on each slide.
    features = common if ds != B else output_genes
    xy, counts, sizes, lib, comp, diagnostics, regions = tile(
        path, common, features, args.tile_size_um, types, epithelial_interface=(ds==A))
    chosen = pd.Index(features).get_indexer(output_genes)
    pseudo = np.log2(1 + counts[:, chosen].sum(0)*1e6/lib.sum())
    diagnostics.update(tile_size_um=args.tile_size_um, included_tiles=len(xy), included_cells=int(sum(sizes)))
    collar, interior = regions
    marker = None
    if ds != B:
        comp, nmf = nmf_proxy(counts, lib, 6 if ds == A else 5)
        diagnostics.update(nmf)
    if ds == A:
        marker = marker_design(counts, lib, features)
    matrix = sparse.csc_matrix(counts[:, chosen])
    del counts
    obs = pd.DataFrame(dict(patient_id=info["patient_id"], section_id=info["section_id"],
                            group=int(info["condition"] == args.case_label), exposure=lib/1e4),
                       index=pd.Index(np.arange(len(xy)).astype(str)))
    sample = ad.AnnData(matrix, obs=obs, var=pd.DataFrame(index=output_genes),
                        obsm=dict(spatial=xy, composition=comp), uns=dict(spatial_unit="um", pitch=args.tile_size_um))
    def run():
        return pw.analyze_section(sample, args.wavelengths, counts=True, reference="none", block_size=32,
                                  nugget_power=2, collar=collar, interior=interior, boundary_reference=False,
                                  trace_options=dict(mode="auto", probes=96, seed=SEED))
    primary = run()
    secondary = None
    if marker is not None:
        sample.obsm["composition"] = marker
        secondary = run()
    preview = None
    if figure:
        rng = np.random.default_rng(SEED)
        ids = np.sort(rng.choice(len(xy), min(512, len(xy)), replace=False))
        preview = dict(patient_id=info["patient_id"], section_id=info["section_id"], condition=info["condition"],
                       xy_um=xy[ids].tolist(), cells_per_tile=sizes[ids].tolist(),
                       gene_cp10k=pd.DataFrame(matrix[ids].toarray()/lib[ids, None]*1e4, columns=output_genes))
        if collar is not None:
            preview.update(collar=collar[ids].tolist(), interior=interior[ids].tolist())
        if ds == B:
            preview.update(cell_types=types, cell_type_proportions=comp[ids].tolist())
    return primary, secondary, diagnostics, pseudo, preview


def fold_designs(spatial, bulk, names, panels, order):
    folds = []
    for i, name in enumerate(order):
        train = np.arange(len(order)) != i
        ids = pd.Index(names).get_indexer(panels[i])
        sx, bx = spatial[:, ids], bulk[:, ids]
        # A held-out missing value would use the training mean in standardized units.
        # Restrict columns solely by training availability and training variance.
        blocks, gene_lists, raw = [], [], []
        for x in (sx, bx):
            valid = np.isfinite(x[train]).all(0) & (x[train].std(0) > 0)
            z = x[:, valid]
            scaler = StandardScaler().fit(z[train])
            blocks.append(np.nan_to_num(scaler.transform(z), nan=0.))
            gene_lists.append(np.asarray(panels[i])[valid])
            raw.append(z[train])
        folds.append((train, blocks, raw, gene_lists))
    return folds


def classify(labels, folds, audit=False):
    scores = {f"{mode}_k{k}": [] for mode in ("spatial","pseudobulk","combined") for k in (10,20)}
    details = []
    for i, (train, blocks, raw, gene_lists) in enumerate(folds):
        y = labels[train]
        design = np.column_stack((np.ones(len(y)), y))
        eb_t = pw.moderated_model(raw[0], design, [0,1])["t"]
        mean_de = raw[1][y==1].mean(0)-raw[1][y==0].mean(0)
        ranks = [np.argsort(-np.abs(v), kind="stable") for v in (eb_t, mean_de)]
        if audit:
            details.append(dict(spatial_ranked_top20=gene_lists[0][ranks[0][:20]].tolist(),
                                pseudobulk_ranked_top20=gene_lists[1][ranks[1][:20]].tolist()))
        for k in (10,20):
            xs = [b[:, r[:k]] for b,r in zip(blocks,ranks)]
            for mode, x in zip(("spatial","pseudobulk","combined"), [*xs, np.column_stack(xs)]):
                model = LogisticRegression(C=1., solver="lbfgs", tol=1e-9, max_iter=300)
                model.fit(x[train], y)
                scores[f"{mode}_k{k}"].append(float(model.decision_function(x[i:i+1])[0]))
    return scores, details


def lopo(spatial, bulk, names, panels, order, groups):
    folds = fold_designs(spatial, bulk, names, panels, order)
    actual, details = classify(groups, folds, True)
    aucs = {k: roc_auc_score(groups, v) for k,v in actual.items()}
    # Complementary labels negate logistic scores and both ranking statistics,
    # preserving absolute feature ranks and ROC AUC. Enumerate this symmetry exactly.
    exceed = dict.fromkeys(actual, 0)
    total = 0
    for rest in itertools.combinations(range(1,len(groups)), int(groups.sum())-1):
        y = np.zeros_like(groups)
        y[[0,*rest]] = 1
        if np.array_equal(y, groups) or np.array_equal(1-y, groups):
            permed = aucs
        else:
            perm_scores, _ = classify(y, folds)
            permed = {k: roc_auc_score(y, v) for k,v in perm_scores.items()}
        for k in actual:
            exceed[k] += 2*int(permed[k] >= aucs[k]-1e-12)
        total += 2
        if total % 200 == 0:
            print("LOPO label assignments", total, flush=True)
    assert total == 924
    return dict(case="pCR", patient_order=order, observed_labels=groups.tolist(),
                folds=[dict(held_out=p, training_panel_size=len(panel_names), **d)
                       for p,panel_names,d in zip(order,panels,details)],
                spatial_ranking="absolute training-only EB t for signed HF-nugget-debiased energy at prespecified 150 um",
                pseudobulk_ranking="absolute training-group difference in patient log2(1 + common biological panel CPM)",
                feature_count="k per modality; combined concatenates k+k", model="training-only StandardScaler; L2 logistic C=1",
                permutation="one-sided exact balanced patient relabeling with fold reranking and refitting; complementary assignments paired",
                assignments=total, models={k:dict(auc=aucs[k], permutation_p=exceed[k]/total,
                                                  extreme_assignments=exceed[k], decision_scores=v) for k,v in actual.items()})


def table_top(frame, by, keys, n=12, absolute=None):
    t = frame.dropna(subset=by).copy()
    if absolute:
        t["_rank"] = -t[absolute].abs()
        by = [*by, "_rank"]
    return t.sort_values([*by, "gene"], kind="stable")[keys].head(n).to_dict("records")


def summary_tests(result):
    band, omni, contrast = (result[k] for k in ("bands","omnibus","fine_vs_coarse"))
    eb = ["gene","wavelength","effect","eb_t","eb_p","eb_bh","p","bh","n_case","n_ctrl"]
    exact = ["gene","statistic","p","bh","assignments","n_case","n_ctrl"]
    return dict(exact_omnibus_top=table_top(omni,["p"],exact,absolute="statistic"),
                eb_band_top=table_top(band,["eb_p"],eb),
                fine_vs_coarse_top=table_top(contrast,["p"],[k for k in eb if k!="wavelength"],absolute="t"),
                exact_omnibus_bh05=int((omni.bh<.05).sum()),
                eb_any_band_bh05=int(band.loc[band.eb_bh<.05,"gene"].nunique()),
                eb_bh05_by_scale={str(w):int((g.eb_bh<.05).sum()) for w,g in band.groupby("wavelength")},
                fine_vs_coarse_exact_bh05=int((contrast.bh<.05).sum()))


def shares(frame):
    records = []
    for label, part in [("all",frame), ("case",frame[frame.group==1]), ("control",frame[frame.group==0])]:
        part = part[part.eligible]
        for w, g in part.groupby("wavelength"):
            # Each included section has equal weight; ratio of mean composition and mean total.
            energy = g.groupby("gene")[["composition","total","debiased"]].mean()
            v = (energy.composition/energy.total).replace([np.inf,-np.inf], np.nan).dropna()
            assert np.all((v >= -1e-10) & (v <= 1+1e-10))
            records.append(dict(group=label, wavelength_um=w, genes=len(v), n_sections=g.section_id.nunique(),
                                comp_share_q10_q25_median_q75_q90=v.quantile([.1,.25,.5,.75,.9]).tolist(),
                                median_gene_debiased_energy=energy.debiased.median()))
    return records


def sensitivity(primary, other, pairs):
    a, b = primary["bands"], other["bands"]
    out = []
    for p,q in pairs:
        joined = a[a.wavelength==p].merge(b[b.wavelength==q], on="gene", suffixes=("_a","_b"))
        z = joined[["effect_a","effect_b"]].dropna()
        rho = spearmanr(z.effect_a,z.effect_b).statistic if len(z)>=2 else None
        out.append(dict(primary_um=p, secondary_um=q, n_genes=len(z), spearman_effect=rho))
    return out


def compact_sections(tables):
    # Store common section/scale diagnostics once, with aligned per-gene vectors.
    data = []
    for (sid,w), group in tables.groupby(["section_id","wavelength"], sort=False):
        group = group.sort_values("gene")
        record = dict(section_id=sid, wavelength_um=w, genes=group.gene.tolist())
        for k in group:
            if k in ("gene","wavelength","section_id"):
                continue
            x = group[k]
            record[k] = x.iloc[0] if x.nunique(dropna=False)==1 else x.tolist()
        data.append(record)
    return data


def json_data(x):
    if isinstance(x, pd.DataFrame):
        return x.to_dict("records")
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def save(path, data):
    raw = orjson.dumps(data, default=json_data, option=orjson.OPT_SERIALIZE_NUMPY)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify_files(ds):
    prefix, _, _, n, target, _, waves = CONFIG[ds]
    result_path = ROOT / "results"
    for suffix in ("physwave","explorer","summary"):
        doc = orjson.loads((result_path/f"{prefix}_{suffix}.json").read_bytes())
        # orjson rejects NaN/Infinity tokens on read. Required measured endpoints must also be non-null.
        assert doc["metadata"]["condition_provenance"] == PROVENANCE[ds]
        if suffix == "explorer":
            assert len(doc["features"]) == target and doc["wavelengths_um"] == waves
            for f in doc["features"]:
                assert len(f["bands"]) == len(waves) and 0 < f["pvalue"] <= f["fdr"]+1e-12
                assert np.isfinite(f["delta_e_adj"]) and sum(map(len,f["patient_values"].values())) >= 4
        if suffix == "physwave":
            assert len(doc["sections"]) == n and len(doc["genes"]) == target
            omnibus = doc["primary"]["energy"]["omnibus"]
            assert len(omnibus) == target and all(r["exact"] for r in omnibus)
            for row in doc["section_endpoints"]:
                if row["eligible"] is not True:
                    continue
                observed = np.asarray(row["adjusted"])
                np.testing.assert_allclose(observed + np.asarray(row["composition"]), row["total"],
                                           atol=1e-10, rtol=2e-10)
                noise = np.asarray(row["nugget_variance"])
                np.testing.assert_allclose(observed - noise*np.asarray(row["band_trace"]),
                                           row["debiased"], atol=1e-10, rtol=2e-10)
            if ds == A:
                assert doc["lopo"]["assignments"] == 924
                assert len(doc["lopo_inputs"]["training_panels_by_held_out"]) == 12
                subset = doc["primary"]["boundary_four_marker_subset"]["omnibus"]
                assert all(row["assignments"] == 21 for row in subset)
        if suffix == "summary":
            assert len(doc["energy"]["exact_omnibus_top"]) and len(doc["energy"]["eb_band_top"])
            if ds in (A,B):
                assert len(doc["representative_sections"]) == 2
            if ds == B:
                assert len(doc["metadata"]["cell_types"])==26
                for section in doc["representative_sections"]:
                    np.testing.assert_allclose(np.sum(section["cell_type_proportions"],axis=1),1)
            if ds == A:
                assert all(0 <= v["auc"] <= 1 and 0 < v["permutation_p"] <= 1
                           for v in doc["lopo"]["models"].values())
        del doc


def run_cohort(ds):
    started = time.perf_counter()
    prefix, case, ctrl, n, target, size, waves = CONFIG[ds]
    paths = sorted(p for p in (ROOT/"data"/"processed"/ds).glob("*.h5ad") if not p.stem.endswith("_cohort"))
    assert len(paths)==n
    det, manifest, types = scan(paths)
    common = det.columns.tolist()
    sizes = np.array([r["cells"] for r in manifest])
    order = [r["patient_id"] for r in manifest]
    assert len(set(order))==n
    labels = [r["condition"] for r in manifest]
    assert set(labels)=={case,ctrl}
    groups = np.array([int(l==case) for l in labels])
    assert groups.sum()==n//2
    if ds==B:
        assert len(types)==26
    required = KEY if ds==A else set()
    genes = panel(det, sizes, target, required)
    folds = []
    if ds==A:
        for i in range(n):
            train = np.arange(n)!=i
            folds.append(panel(det.iloc[train], sizes[train], target, required))
    run_genes = sorted(set(genes).union(*folds))
    representative = set()
    for label in (case,ctrl):
        ids = [i for i,l in enumerate(labels) if l==label]
        representative.add(min(ids, key=lambda i:(abs(sizes[i]-np.median(sizes[ids])),paths[i].name)))
    args = SimpleNamespace(tile_size_um=size, wavelengths=waves, cohort_name=ds, case_label=case, ctrl_label=ctrl,
                           draws=1999, exact_limit=20000, seed=SEED, fine_wavelengths=None, coarse_wavelengths=None)
    alt = SimpleNamespace(**vars(args))
    if ds==C:
        alt.tile_size_um, alt.wavelengths = 50., [150.,250.,600.]
    primary_frames, secondary_frames, previews, pseudobulk = [], [], [], []
    for i,(path,info) in enumerate(zip(paths,manifest)):
        primary, secondary, diag, bulk, preview = section_pass(path,info,common,run_genes,args,ds,types,
                                                              ds in (A,B) and i in representative)
        info["primary"] = diag
        if ds==C:
            secondary, _, info["sensitivity"], _, _ = section_pass(path,info,common,genes,alt,ds,types,False)
        primary_frames.append(primary)
        if secondary is not None:
            secondary_frames.append(secondary[secondary.gene.isin(genes)])
        if preview is not None:
            previews.append(preview)
        pseudobulk.append(bulk)
        print(ds, path.stem, diag["included_tiles"], "tiles;", round(time.perf_counter()-started,1), "s", flush=True)
    all_rows = pd.concat(primary_frames, ignore_index=True)
    primary_frames.clear()
    audit = audit_inputs = None
    if ds==A:
        spatial = all_rows[all_rows.wavelength.eq(waves[0])].pivot(index="patient_id",columns="gene",values="debiased")
        spatial_values = spatial.loc[order,run_genes].to_numpy()
        bulk_values = np.array(pseudobulk)
        audit = lopo(spatial_values, bulk_values, run_genes, folds, order, groups)
        audit_inputs = dict(patient_order=order, genes=run_genes,
                            training_panels_by_held_out=dict(zip(order,folds)),
                            signed_debiased_energy_150um=spatial_values.tolist(),
                            pseudobulk_log2_1_plus_cpm=bulk_values.tolist())
    main = all_rows[all_rows.gene.isin(genes)].copy()
    del all_rows
    def test(frame, settings, endpoint):
        return inference(frame, endpoint, settings, order, groups, genes)
    energy, cube = test(main,args,"debiased")
    results = dict(energy=energy)
    metadata = dict(cohort=ds, seed=SEED, condition_provenance=PROVENANCE[ds], case_label=case, ctrl_label=ctrl,
                    unit_of_replication="patient" if ds==A else "section",
                    groups_contrast=f"{case} minus {ctrl}", tile_size_um=size, wavelengths_um=waves,
                    nugget_power=2, trace_mode="auto", probes=96, gene_selection="common assayed biological genes; pooled fraction of cells >0 at least 2%; descending detection, ties alphabetical; Xenium forced markers",
                    library="all common biological genes; tile counts per 10,000; pseudobulk CPM uses same library",
                    positive_exposure="all cells count toward composition on each nonzero-library tile",
                    inference="equal replicate weights, per-band EB and exact two-sided studentized randomization; omnibus maximum absolute t across eligible scales; BH across genes within each family; null indicates unavailable",
                    comp_share="ratio of equal-section mean E_comp to equal-section mean E_tot per gene and scale; quantiles across genes with positive total",
                    composition={A:"section-local marker-free NMF rank 6 proxy",B:"exact author cell_type proportions per tile",C:"section-local marker-free NMF rank 5 proxy"}[ds])
    if ds==B:
        metadata.update(cell_types=types, coordinate_calibration="Registered ARTISTA coordinates x 0.5 um per DNB for SS2 and FP2 chips.",
                        condition_caveat="Time points have different chip series. Independent animal identities are unavailable; contrasts describe the six sections.")
    if ds==C:
        metadata.update(condition_caveat="Six spatial sections from one unannotated merged GEO slide. LUAD/Normal were inferred using markers. Independent donor identity is unverified; permutations are descriptive section-level comparisons.")
    if ds==A:
        panel_counts = {}
        for row in manifest:
            counts = panel_counts.setdefault(row["condition"], {})
            panel_size = str(row["biological_panel_size"])
            counts[panel_size] = counts.get(panel_size, 0) + 1
        metadata.update(composition_components=6, source_panel_counts_by_condition=panel_counts,
                        boundary_definition="top quartile of per-cell mean count for measured members of EPCAM/KRT8/KRT18/KRT19 on all occupied tiles vs complement; full four on seven slides; EPCAM only on five; missing probes excluded; within 150 um of a shared class-changing tile face; degree <4 excluded from collar and interior",
                        marker_compartments={k:[g for g in v if g in common] for k,v in MARKERS.items()},
                        marker_definition="mean compartment-marker CP10k divided by section mean and normalized across six compartments; all-zero rows uniform",
                        required_markers_absent=sorted(KEY-set(common)), required_markers_retained=sorted(KEY.intersection(genes)))
    summary = dict(metadata=metadata, n_genes=len(genes), n_common_biological=len(common), n_cells=int(sum(sizes)),
                   n_sections=n, energy=summary_tests(energy), scale_comp_share=shares(main))
    if ds==A:
        boundary, _ = test(main,args,"boundary_debiased")
        results["boundary"] = boundary
        summary.update(lopo=audit, boundary=summary_tests(boundary))
        matched = [len(info["primary"]["measured_boundary_markers"]) == 4 for info in manifest]
        subset_order = [p for p, flag in zip(order, matched) if flag]
        subset_rows = main[main.patient_id.isin(subset_order)]
        exact_four, _ = inference(subset_rows, "boundary_debiased", args, subset_order, groups[matched], genes)
        results["boundary_four_marker_subset"] = exact_four
        summary["boundary_four_marker_subset"] = dict(patient_ids=subset_order, n_case=int(groups[matched].sum()),
                                                       n_control=int((1-groups[matched]).sum()), **summary_tests(exact_four))
    secondary_payload = {}
    if secondary_frames:
        sec = pd.concat(secondary_frames, ignore_index=True)
        alt_energy, _ = test(sec,alt,"debiased")
        pairs = list(zip(waves, alt.wavelengths))
        corr = sensitivity(energy,alt_energy,pairs)
        secondary_payload = dict(composition="six marker compartments" if ds==A else metadata["composition"],
                                 tile_size_um=alt.tile_size_um, wavelengths_um=alt.wavelengths,
                                 section_endpoints=compact_sections(sec), energy=alt_energy)
        summary["composition_sensitivity" if ds==A else "tile_size_sensitivity"] = dict(
            comparison="signed group mean difference in nugget-debiased energy per gene",
            primary_tile_um=size, secondary_tile_um=alt.tile_size_um, correlations=corr, energy=summary_tests(alt_energy))
        if ds==A:
            alt_boundary, _ = test(sec,alt,"boundary_debiased")
            secondary_payload["boundary"] = alt_boundary
            summary["composition_sensitivity"]["boundary_correlations"] = sensitivity(boundary,alt_boundary,pairs)
    view = explorer(main,{"nugget_p2":results},cube,genes,groups,args)
    view["metadata"] = metadata
    if previews:
        top = list(dict.fromkeys(row["gene"] for row in summary["energy"]["eb_band_top"]))[:5]
        if ds == B and "PIDD1 | AMEX60DD004419" not in top:
            top.append("PIDD1 | AMEX60DD004419")
        for preview in previews:
            values = preview.pop("gene_cp10k")
            preview["gene_cp10k"] = {g:values[g].tolist() for g in top}
        summary.update(representative_selection="closest to group median cell count; deterministic sample of up to 512 occupied positive-library tiles per section; values are measured tile CP10k",
                       representative_sections=previews)
    full = dict(metadata=metadata, sections=manifest, genes=genes, section_endpoints=compact_sections(main),
                primary=results, secondary=secondary_payload)
    if ds==A:
        full["lopo_inputs"] = audit_inputs
        full["lopo"] = audit
    dest = ROOT/"results"
    dest.mkdir(exist_ok=True)
    analysis_s = time.perf_counter()-started
    for suffix, obj in [("physwave",full),("explorer",view),("summary",summary)]:
        save(dest/f"{prefix}_{suffix}.json",obj)
    verify_files(ds)
    memory = psutil.Process().memory_info().peak_wset
    perf = dict(analysis_seconds=analysis_s, wall_seconds=time.perf_counter()-started, peak_rss_bytes=memory,
                peak_rss_gib=memory/2**30, measurement="isolated Windows cohort worker, process high-water working set; wall clock from input scan through initial write and JSON re-read")
    assert memory < 4_000_000_000, perf
    # Append the final measurements after verification without copying a large document again.
    for suffix in ("physwave","summary"):
        with (dest/f"{prefix}_{suffix}.json").open("r+b") as f:
            f.seek(-1,os.SEEK_END)
            assert f.read(1)==b"}"
            f.seek(-1,os.SEEK_END)
            f.write(b',"performance":'+orjson.dumps(perf)+b"}")
    print(ds, perf, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",choices=list(CONFIG))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.verify:
        for ds in ([args.cohort] if args.cohort else CONFIG):
            verify_files(ds)
            for suffix in ("physwave","summary"):
                doc = orjson.loads((ROOT/"results"/f"{CONFIG[ds][0]}_{suffix}.json").read_bytes())
                assert 0 < doc["performance"]["peak_rss_bytes"] < 4_000_000_000
                assert doc["performance"]["wall_seconds"] >= doc["performance"]["analysis_seconds"] > 0
                del doc
            print(ds, "verified", flush=True)
    elif args.cohort:
        with threadpool_limits(limits=1):
            run_cohort(args.cohort)
    else:
        for ds in (B,C,A):
            subprocess.run([sys.executable,"-B",__file__,"--cohort",ds],check=True)
        subprocess.run([sys.executable,"-B",__file__,"--verify"],check=True)

