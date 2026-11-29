"""Run patient-replicated PhysWave analysis on standardized spatial AnnData files."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import physwave as pw
from _visium_geometry import visium_edges
from physwave.schema import UNIT_FACTORS, boolean_mask, composition_matrix


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory with section or cohort .h5ad files")
    parser.add_argument("--cohort-name", required=True)
    parser.add_argument("--wavelengths", nargs="+", type=float, default=[150., 400., 1000.], metavar="UM")
    parser.add_argument("--fine-wavelengths", nargs="+", type=float, help="Fine contrast bands (default: shortest)")
    parser.add_argument("--coarse-wavelengths", nargs="+", type=float, help="Coarse contrast bands (default: longest)")
    parser.add_argument("--condition-col", default="condition")
    parser.add_argument("--case-label", required=True)
    parser.add_argument("--ctrl-label", required=True)
    parser.add_argument("--paired", action="store_true",
                        help="Compare the two conditions within the same patients, averaging repeat sections per condition")
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--section-col", default="section_id")
    parser.add_argument("--composition-key", help="obsm simplex, obs labels, or obs proportion columns matching a prefix (e.g. ct_*)")
    parser.add_argument("--composition-components", type=int, default=4, help="Marker-free NMF proxy rank")
    parser.add_argument("--boundary-col", help="obs Boolean biological collar mask")
    parser.add_argument("--interior-col", help="obs Boolean interior mask (default: complement of collar)")
    parser.add_argument("--layer", help="Assay layer (default: layers['counts'] for counts if present, else X)")
    parser.add_argument("--assay", choices=["counts", "linear"], default="counts")
    parser.add_argument("--exposure-col", help="Positive count exposure (default: obs.exposure or library size / 10000)")
    parser.add_argument("--mesh", choices=["auto", "visium", "grid", "tiles"], default="auto")
    parser.add_argument("--tile-size-um", type=float, default=50., help="Width of occupied square tiles for single cells")
    parser.add_argument("--spot-spacing-um", type=float, help="Physical center spacing for Visium array calibration")
    parser.add_argument("--microns-per-unit", type=float, help="Explicit coordinate calibration, e.g. micrometres per pixel")
    parser.add_argument("--footprint-um", type=float, default=0., help="Minimum resolvable band is twice max(pitch, footprint)")
    parser.add_argument("--trace-mode", choices=["exact", "auto"], default="exact",
                        help="Auto uses a seeded shared Hutch++ sketch above 256 sites")
    parser.add_argument("--probes", type=int, default=96)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--draws", type=int, default=1999, help="Monte Carlo patient assignments above exact limit")
    parser.add_argument("--exact-limit", type=int, help="Maximum enumerated label assignments (default 20000), "
                        "or distinct two-sided sign patterns in paired mode (default 524288)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--explorer-json", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.exact_limit is None:
        args.exact_limit = 2**19 if args.paired else 20000
    if args.case_label == args.ctrl_label or (args.interior_col and not args.boundary_col):
        parser.error("distinct group labels required; --interior-col requires --boundary-col")
    if args.out_json.resolve() == args.explorer_json.resolve() or any(
            path.suffix.lower() != ".json" for path in (args.out_json, args.explorer_json)):
        parser.error("supply two distinct .json output paths")
    for value in [*args.wavelengths, args.tile_size_um, args.spot_spacing_um, args.microns_per_unit]:
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error("lengths and calibration factors must be finite and positive")
    if min(args.composition_components, args.block_size, args.probes, args.draws) < 1 or args.exact_limit < 0:
        parser.error("invalid block size, component, probe or assignment count")
    args.wavelengths = sorted(set(args.wavelengths))
    fine = args.fine_wavelengths or args.wavelengths[:1]
    coarse = args.coarse_wavelengths or args.wavelengths[-1:]
    if (not set(fine + coarse) <= set(args.wavelengths) or len(set(fine)) != len(fine) or
            len(set(coarse)) != len(coarse) or (len(args.wavelengths) > 1 and max(fine) >= min(coarse))):
        parser.error("fine and coarse wavelengths must be ordered disjoint subsets of --wavelengths")
    return args


def coordinates(a, obs, ids, kind, args):
    edges = visium_edges(obs) if kind == "visium" else None
    unit_record = a.uns.get("spatial_units", {})
    unit = a.uns.get("spatial_unit", unit_record.get("obsm_spatial_units") if isinstance(unit_record, dict) else unit_record)
    factor = UNIT_FACTORS.get(str(unit).lower().replace("metre", "meter"))
    if unit == "spacing":
        factor = args.spot_spacing_um
    if args.microns_per_unit is not None:
        factor = args.microns_per_unit
    if "spatial" in a.obsm:
        xy = np.asarray(a.obsm["spatial"])[ids].astype(float)
    elif kind == "visium" and args.spot_spacing_um:
        r, c = obs.array_row.to_numpy(), obs.array_col.to_numpy()
        xy = np.column_stack((c/2, r*np.sqrt(3)/2))
        factor = args.spot_spacing_um
    else:
        raise ValueError("missing obsm['spatial'] or calibrated Visium array coordinates")
    if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
        raise ValueError("invalid tissue coordinates")
    distances = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1) if edges is not None else []
    if len(distances) and np.min(distances) <= 0:
        raise ValueError("coincident Visium array neighbors")
    if factor is None and kind == "visium" and args.spot_spacing_um and len(distances):
        factor = args.spot_spacing_um / np.median(distances)
    if factor is None or not np.isfinite(factor) or factor <= 0:
        raise ValueError("unresolved physical coordinate unit; supply --microns-per-unit or calibrated Visium spacing")
    xy *= factor
    mesh = None
    if kind == "visium":
        pitch = np.median(distances)*factor if len(distances) else args.spot_spacing_um
        if pitch is None:
            raise ValueError("isolated Visium spots require --spot-spacing-um")
        if args.spot_spacing_um and not np.isclose(pitch, args.spot_spacing_um, rtol=.1):
            raise ValueError("declared spot spacing and calibrated neighbor distances disagree")
        mesh = pw.finite_volume_mesh(xy, np.full(len(xy), np.sqrt(3)*pitch**2/2), edges,
                                     (pitch/np.sqrt(3))/(np.asarray(distances)*factor), pitch=pitch)
    return xy, float(factor), mesh


def marker_free(matrix, exposure, args):
    """Deterministic section-local expression factors. They have no cell-type labels."""
    rate = sparse.csr_matrix(matrix, dtype=float).multiply((1/exposure)[:, None]).tocsr()
    mean = np.asarray(rate.mean(axis=0)).ravel()
    variance = np.asarray(rate.power(2).mean(axis=0)).ravel() - mean**2
    cols = np.argsort(-variance, kind="stable")[:256]
    cols = cols[variance[cols] > 0]
    rank = min(args.composition_components, len(cols), len(exposure))
    if rank <= 1:
        return np.ones((len(exposure), 1))
    x = rate[:, cols].toarray()
    x -= np.minimum(0, x.min(axis=0))
    x /= np.maximum(x.max(axis=0), np.finfo(float).tiny)
    w = NMF(n_components=rank, init="nndsvda", random_state=args.seed, max_iter=500).fit_transform(x)
    total = w.sum(axis=1, keepdims=True)
    return np.divide(w, total, out=np.full_like(w, 1/rank), where=total > 0)


def measured_panel(a, sid):
    measured = (boolean_mask(a.var.measured, (a.n_vars,), "measured") if "measured" in a.var
                else np.ones(a.n_vars, bool))
    panels = a.uns.get("measured_genes_by_section")
    if panels is not None:
        if sid not in panels:
            raise ValueError(f"no panel membership for section {sid}")
        names = np.asarray(panels[sid])
        if not pd.Index(names).isin(a.var_names).all():
            raise ValueError(f"unknown feature in measured panel for {sid}")
        return measured & a.var_names.isin(names), "uns.measured_genes_by_section"
    masks = a.varm.get("measured_by_section")
    if masks is not None:
        if not isinstance(masks, pd.DataFrame) or sid not in masks:
            raise ValueError("varm.measured_by_section requires named section columns")
        return measured & boolean_mask(masks[sid], (a.n_vars,), sid), "varm.measured_by_section"
    return measured, "var.measured" if "measured" in a.var else "file var_names"


def prepare(a, ids, patient, section, group, args):
    obs = a.obs.iloc[ids]
    for key in ["tissue_mask", "in_tissue"]:
        if key in obs:
            ids = ids[boolean_mask(obs[key], (len(ids),), key)]
            obs = a.obs.iloc[ids]
    if not len(ids):
        raise ValueError("empty tissue section")
    if not a.var_names.is_unique or not obs.index.is_unique:
        raise ValueError("duplicate feature or within-section observation IDs")
    layer = args.layer or ("counts" if args.assay == "counts" and "counts" in a.layers else None)
    matrix = (a.X if layer is None else a.layers[layer])[ids, :]
    measured, panel_source = measured_panel(a, section)
    names = a.var_names[measured]
    if not len(names):
        raise ValueError("empty measured panel")
    matrix = sparse.csr_matrix(matrix[:, measured], dtype=float)
    if not np.isfinite(matrix.data).all():
        raise ValueError("nonfinite measured expression")
    if args.assay == "counts" and ((matrix.data < 0).any() or (matrix.data != np.floor(matrix.data)).any()):
        raise ValueError("count mode requires raw integer counts; check --layer and --assay")
    exposure_key = args.exposure_col or ("exposure" if "exposure" in obs else None)
    if args.assay == "linear":
        exposure = np.ones(len(obs))
        exposure_source = "linear field"
    elif exposure_key:
        exposure = obs[exposure_key].to_numpy(float)
        exposure_source = exposure_key
    else:
        exposure = np.asarray(matrix.sum(axis=1)).ravel()/1e4
        keep = exposure > 0
        exposure, matrix, ids = exposure[keep], matrix[keep], ids[keep]
        obs = a.obs.iloc[ids]
        exposure_source = "measured library size / 10000"
    if not len(obs) or not np.isfinite(exposure).all() or (exposure <= 0).any():
        raise ValueError("no positive tissue exposures or invalid exposure column")
    supplied = args.composition_key
    if supplied is None:
        supplied = next((k for k in ("composition", "cell_type") if k in a.obsm or k in obs), None)
    if supplied is None and any(str(k).startswith("ct_") for k in obs):
        supplied = "ct_*"
    comp = None
    if supplied is not None and supplied.endswith("*"):
        columns = [k for k in obs if str(k).startswith(supplied[:-1])]
        if not columns:
            raise ValueError(f"no composition columns matching {supplied}")
        proportions = obs[columns].to_numpy(float)
        # Staging uses all-zero one-hot rows for an unannotated cortical layer.
        unknown = (proportions == 0).all(axis=1)
        if unknown.any():
            proportions = np.column_stack((proportions, unknown))
        comp = composition_matrix(proportions, len(ids))
    elif supplied in a.obsm:
        raw = a.obsm[supplied]
        comp = composition_matrix(raw.iloc[ids] if isinstance(raw, pd.DataFrame) else raw[ids], len(ids))
    elif supplied is not None:
        codes, levels = pd.factorize(obs[supplied])
        if (codes < 0).any():
            raise ValueError("missing discrete composition labels")
        comp = np.eye(len(levels))[codes]
    kind = args.mesh
    if kind == "auto":
        kind = ("visium" if {"array_row", "array_col"} <= set(obs) else
                "grid" if "pitch" in a.uns else "tiles")
    xy, factor, mesh = coordinates(a, obs, ids, kind, args)
    collar = interior = None
    if args.boundary_col:
        collar = boolean_mask(obs[args.boundary_col], (len(obs),), args.boundary_col)
        interior = boolean_mask(obs[args.interior_col], (len(obs),), args.interior_col) if args.interior_col else ~collar
        if (collar & interior).any():
            raise ValueError("collar and interior overlap")
    uns = dict(spatial_unit="um")
    if kind == "tiles":
        origin = xy.min(axis=0)
        ij, codes = np.unique(np.floor((xy-origin)/args.tile_size_um).astype(int), axis=0, return_inverse=True)
        xy = origin + (ij + .5)*args.tile_size_um
        membership = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                                       shape=(len(ij), len(codes)))
        sizes = np.bincount(codes)
        matrix = membership @ matrix
        exposure = np.asarray(membership @ exposure)
        if args.assay == "linear":
            matrix = matrix.multiply((1/sizes)[:, None]).tocsr()
            exposure = np.ones(len(sizes))
        if comp is not None:
            comp = (membership @ comp)/sizes[:, None]
        if collar is not None:
            collar, interior = (membership @ collar == sizes), (membership @ interior == sizes)
        uns["pitch"] = args.tile_size_um
    elif kind == "grid":
        uns.update(pitch=float(a.uns["pitch"])*factor, grid_rotation=float(a.uns.get("grid_rotation", 0.)))
    if comp is None:
        comp = marker_free(matrix, exposure, args)
    site_obs = pd.DataFrame(dict(patient_id=patient, section_id=section, group=group, exposure=exposure),
                            index=pd.Index(np.arange(len(xy)).astype(str)))
    section_ad = ad.AnnData(matrix.tocsc(), obs=site_obs, var=pd.DataFrame(index=names),
                            obsm=dict(spatial=xy, composition=comp), uns=uns)
    table = pw.analyze_section(section_ad, args.wavelengths, mesh=mesh, counts=args.assay == "counts",
                               reference="none", nugget_power=2, block_size=args.block_size,
                               footprint=args.footprint_um, collar=collar, interior=interior, boundary_reference=False,
                               trace_options=dict(mode=args.trace_mode, seed=args.seed, probes=args.probes))
    diagnostics = dict(patient_id=patient, section_id=section, group=group, n_observations=len(ids),
                       n_sites=len(xy), n_measured=len(names), panel_source=panel_source, mesh=kind, pitch_um=mesh.pitch if mesh else uns["pitch"],
                       microns_per_coordinate_unit=factor, assay_layer=layer or "X", exposure=exposure_source,
                       composition=supplied or "marker_free_nmf_proxy", composition_columns=comp.shape[1])
    return table, diagnostics


def collect(args):
    paths = sorted(args.input_dir.glob("*.h5ad"), key=lambda p: (p.stem.endswith("_cohort"), p.name))
    if not paths:
        raise ValueError(f"no .h5ad files in {args.input_dir}")
    frames, manifest, seen, groups = [], [], {}, {}
    for path in paths:
        # Backed AnnData can still load the entire counts layer. Read just obs
        # before opening a staging aggregate that duplicates the section files.
        if seen and path.stem.endswith("_cohort"):
            with h5py.File(path, "r") as handle:
                obs = ad.io.read_elem(handle["obs"])
            matching = obs[obs[args.condition_col].astype(str).isin([args.case_label, args.ctrl_label])]
            triples = matching[[args.patient_col, args.section_col, args.condition_col]].astype(str).drop_duplicates()
            if all((p, s) in seen for p, s, label in triples.itertuples(index=False, name=None)):
                if any(seen[p, s] != label for p, s, label in triples.itertuples(index=False, name=None)):
                    raise ValueError(f"inconsistent section condition in {path.name}")
                continue
        a = ad.read_h5ad(path, backed="r")
        try:
            keys = [args.patient_col, args.section_col, args.condition_col]
            meta = a.obs[keys]
            if meta.isna().any().any():
                raise ValueError(f"{path.name}: missing patient, section or condition")
            for (pid, sid), ids in meta.groupby(keys[:2], observed=True, sort=False).indices.items():
                ids = np.sort(ids)
                labels = meta.iloc[ids][args.condition_col].astype(str).unique()
                if len(labels) != 1:
                    raise ValueError(f"{path.name}: inconsistent condition in section {sid}")
                label = labels[0]
                if label not in (args.case_label, args.ctrl_label):
                    continue
                pid, sid = str(pid), str(sid)
                groups.setdefault(pid, set()).add(label)
                if not args.paired and len(groups[pid]) > 1:
                    raise ValueError(f"inconsistent condition for patient {pid}")
                if (pid, sid) in seen:
                    if seen[pid, sid] != label:
                        raise ValueError(f"inconsistent section condition in {path.name}")
                    if path.stem.endswith("_cohort"):
                        continue
                    raise ValueError(f"duplicate section {pid}/{sid} in {path.name}")
                seen[pid, sid] = label
                table, info = prepare(a, ids, pid, sid, int(label == args.case_label), args)
                frames.append(table)
                manifest.append(dict(file=path.name, condition=label, **info))
        finally:
            a.file.close()
    if set(seen.values()) != {args.case_label, args.ctrl_label}:
        raise ValueError("both requested condition labels must occur")
    return pd.concat(frames, ignore_index=True), manifest, groups


def mask_families(mask):
    """Group features by their exact observed patient population."""
    unique, codes = np.unique(mask.T, axis=0, return_inverse=True)
    for i, patients in enumerate(unique):
        yield patients, np.flatnonzero(codes == i)


def inference(sections, endpoint, args, patient_order, groups, genes):
    keys = ["patient_id", "section_id", "group", "gene", "wavelength", "eligible", endpoint]
    selected = sections.reindex(columns=keys)
    paired = getattr(args, "paired", False)
    patients = pd.concat([pw.aggregate_patients(frame, endpoint=endpoint)
                          for _, frame in selected.groupby("group", observed=True)], ignore_index=True)
    waves = args.wavelengths
    p, g, w = [pd.Index(order).get_indexer(patients[key]) for order, key in
               [(patient_order, "patient_id"), (genes, "gene"), (waves, "wavelength")]]
    if paired:
        stages = np.full((len(patient_order), 2, len(genes), len(waves)), np.nan)
        stages[p, patients.group.to_numpy(int), g, w] = patients[endpoint]
        cube = stages[:, 1] - stages[:, 0]
        display = stages.reshape(-1, len(genes), len(waves))
    else:
        cube = np.full((len(patient_order), len(genes), len(waves)), np.nan)
        cube[p, g, w] = patients[endpoint]
        display = cube
    randomization = dict(draws=args.draws, exact_limit=args.exact_limit, seed=args.seed)

    def group_counts(mask):
        if paired:
            return int(mask.sum()), int(mask.sum())
        return np.bincount(groups[mask], minlength=2)

    def randomize(y, mask):
        if paired:
            res = pw.paired_sign_flip_test(y, max_exact_patients=min(30, args.exact_limit.bit_length()),
                                          draws=args.draws, seed=args.seed)
            res["assignments"] = res["patterns_evaluated"]
            return res
        return pw.patient_randomization(y, groups[mask], **randomization)

    def band_tests(values):
        result = pd.DataFrame({"gene": genes})
        for name in ["n_case", "n_ctrl", "assignments", "effect", "t", "p", "eb_t", "eb_p",
                     "eb_prior_df", "eb_prior_variance", "eb_residual_df", "eb_posterior_variance"]:
            result[name] = np.nan
        result["exact"] = False
        for mask, cols in mask_families(np.isfinite(values)):
            nc, nt = group_counts(mask)
            result.loc[cols, ["n_case", "n_ctrl", "assignments"]] = [nt, nc, 0]
            if min(nt, nc) == 0:
                continue
            y = values[np.ix_(mask, cols)]
            if paired:
                result.loc[cols, "effect"] = y.mean(0)
                design, contrast = np.ones((len(y), 1)), [1]
            else:
                labels = groups[mask]
                result.loc[cols, "effect"] = y[labels == 1].mean(0)-y[labels == 0].mean(0)
                design, contrast = np.column_stack((np.ones(len(y)), labels)), [0, 1]
            if min(nt, nc) < 2:
                continue
            permutation = randomize(y[:, :, None], mask)
            for name, data in [("t", permutation["t"].ravel()), ("p", permutation["p_band"].ravel()),
                               ("exact", permutation["exact"]), ("assignments", permutation["assignments"])]:
                result.loc[cols, name] = data
            eb = pw.moderated_model(y, design, contrast)
            for name, field in [("t", "t"), ("p", "p"), ("prior_df", "prior_df"),
                                ("prior_variance", "prior_variance"), ("residual_df", "df"),
                                ("posterior_variance", "posterior_variance")]:
                result.loc[cols, "eb_"+name] = eb[field]
        for key in ["p", "eb_p"]:
            prefix = "" if key == "p" else "eb_"
            result[prefix+"bh"] = pw.adjust_pvalues(result[key])
            result[prefix+"holm"] = pw.adjust_pvalues(result[key], "holm")
        return result

    bands = pd.concat([band_tests(cube[:, :, j]).assign(wavelength=w) for j, w in enumerate(waves)],
                      ignore_index=True)
    active = np.isfinite(cube).any(axis=(0, 1))
    joint = cube[:, :, active]
    omnibus = pd.DataFrame(dict(gene=genes, n_case=0, n_ctrl=0, assignments=0, exact=False,
                                p=np.nan, statistic=np.nan))
    if active.any():
        for mask, cols in mask_families(np.isfinite(joint).all(axis=2)):
            nc, nt = group_counts(mask)
            omnibus.loc[cols, ["n_ctrl", "n_case"]] = [nc, nt]
            if min(nc, nt) >= 2:
                res = randomize(joint[mask][:, cols], mask)
                for key, value in [("p", res["p_omnibus"]), ("statistic", res["omnibus"]),
                                   ("exact", res["exact"]), ("assignments", res["assignments"])]:
                    omnibus.loc[cols, key] = value
    omnibus["bh"] = pw.adjust_pvalues(omnibus.p)
    omnibus["holm"] = pw.adjust_pvalues(omnibus.p, "holm")
    fine = args.fine_wavelengths or [waves[0]]
    coarse = args.coarse_wavelengths or [waves[-1]]
    contrast = band_tests(pw.scale_contrast(cube, waves, fine=fine, coarse=coarse)) if len(waves) > 1 else None
    return dict(patients=patients, bands=bands, omnibus=omnibus, omnibus_wavelengths=np.asarray(waves)[active].tolist(),
                fine_vs_coarse=contrast), display


def explorer(sections, results, cube, genes, groups, args):
    primary = results["nugget_p2"]["energy"]
    bands = primary["bands"].set_index(["gene", "wavelength"])
    omnibus = primary["omnibus"].set_index("gene")
    contrast = primary["fine_vs_coarse"]
    fine = contrast.set_index("gene").effect if contrast is not None else {}
    boundary = results["nugget_p2"].get("boundary")
    boundary = boundary["bands"].set_index(["gene", "wavelength"]).effect if boundary else {}
    energies = sections.reindex(columns=["patient_id", "group", "gene", "wavelength", "composition", "adjusted"])
    energies = energies.groupby(["patient_id", "group", "gene", "wavelength"], observed=True)[
        ["composition", "adjusted"]].mean().groupby(["gene", "wavelength"]).mean()
    features = []
    for i, gene in enumerate(genes):
        measures = bands.loc[gene].reindex(args.wavelengths)
        eligible = measures.t.abs().dropna()
        peak = float(eligible.idxmax()) if len(eligible) else None
        peak_id = (gene, peak)
        decomposition = energies.loc[gene].reindex(args.wavelengths)
        share = np.nan
        strip = dict(case=[], control=[])
        if peak is not None:
            e = decomposition.loc[peak]
            if e.sum() > 0:
                share = e.composition/e.sum()
            v = cube[:, i, args.wavelengths.index(peak)]
            valid = np.isfinite(v)
            if getattr(args, "paired", False):
                valid = np.repeat(valid.reshape(-1, 2).all(axis=1), 2)
            for key, group in [("case", 1), ("control", 0)]:
                strip[key] = v[(groups == group) & valid].tolist()
        features.append(dict(feature=gene, peak_wavelength_um=peak,
                             delta_e_adj=measures.at[peak, "effect"] if peak is not None else None,
                             fine_vs_coarse=fine.get(gene), comp_share=share, boundary_d=boundary.get(peak_id),
                             pvalue=omnibus.at[gene, "p"], fdr=omnibus.at[gene, "bh"], patient_values=strip,
                             bands=[dict(wavelength_um=w, e_comp=row.composition, e_adj=row.adjusted)
                                    for w, row in decomposition.iterrows()]))
    features.sort(key=lambda f: (f["fdr"] if np.isfinite(f["fdr"]) else 2, f["feature"]))
    return dict(cohort_name=args.cohort_name, wavelengths_um=args.wavelengths, n_patients_case=int(groups.sum()),
                n_patients_ctrl=int(len(groups)-groups.sum()), case_label=args.case_label, ctrl_label=args.ctrl_label,
                endpoint="nugget_p2", band_decomposition="patient-averaged raw additive energies",
                peak_rule="largest absolute studentized band contrast (shortest wavelength breaks ties)",
                features=features)


def write_json(path, payload):
    """Stream large tables, preserve double precision and replace nonfinite values with null."""
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        return None if isinstance(value, float) and not np.isfinite(value) else value

    def emit(out, value):
        if isinstance(value, pd.DataFrame):
            out.write("[")
            for j in range(0, len(value), 1000):
                chunk = value.iloc[j:j+1000].to_dict("records")
                if j:
                    out.write(",")
                out.write(json.dumps(clean(chunk), ensure_ascii=False, allow_nan=False, separators=(",", ":"))[1:-1])
            out.write("]")
        elif isinstance(value, dict):
            out.write("{")
            for j, (key, child) in enumerate(value.items()):
                if j:
                    out.write(",")
                out.write(json.dumps(key)+":")
                emit(out, child)
            out.write("}")
        elif isinstance(value, list):
            out.write("[")
            for j, child in enumerate(value):
                if j:
                    out.write(",")
                out.write(json.dumps(clean(child), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            out.write("]")
        else:
            out.write(json.dumps(clean(value), ensure_ascii=False, allow_nan=False))

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with temp.open("w", encoding="utf-8") as out:
            emit(out, payload)
            out.write("\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    args = arguments(argv)
    with threadpool_limits(limits=1):
        measured, manifest, labels = collect(args)
        patient_order = sorted(p for p in labels if not args.paired or len(labels[p]) == 2)
        if args.paired and len(patient_order) < 2:
            raise ValueError("Paired inference requires at least two patients measured in both conditions")
        sections = measured[measured.patient_id.isin(patient_order)]
        groups = (np.tile([0, 1], len(patient_order)) if args.paired else
                  np.array([int(args.case_label in labels[p]) for p in patient_order]))
        genes = sorted(sections.gene.unique())
        results = {}
        for method, energy, boundary in [("nugget_p2", "debiased", "boundary_debiased"), ("raw", "adjusted", "boundary")]:
            endpoints = [("energy", energy)]
            if args.boundary_col:
                endpoints.append(("boundary", boundary))
            results[method] = {}
            for channel, column in endpoints:
                result, cube = inference(sections, column, args, patient_order, groups, genes)
                results[method][channel] = result
                if method == "nugget_p2" and channel == "energy":
                    primary_cube = cube
        view = explorer(sections, results, primary_cube, genes, groups, args)
        report = dict(schema_version=1, cohort_name=args.cohort_name, wavelengths_um=args.wavelengths,
                      case_label=args.case_label, ctrl_label=args.ctrl_label, primary_method="nugget_p2",
                      n_patients_case=int(groups.sum()), n_patients_ctrl=int(len(groups)-groups.sum()),
                      settings={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
                      inference=dict(effect="case minus control, equal eligible sections per patient",
                                     omnibus="complete patients across all cohort-estimable wavelengths per method/channel",
                                     multiplicity="BH and Holm across measured genes within each test family",
                                     moderation="within channel, scale or contrast, and identical patient set",
                                     fine=args.fine_wavelengths or [args.wavelengths[0]],
                                     coarse=args.coarse_wavelengths or [args.wavelengths[-1]],
                                     missing="panel membership follows each section file, or explicit membership in a merged file; absent genes have no section row",
                                     combined_panel="a combined-only file without per-section membership declares a shared panel",
                                     marker_free="section-local NMF of expression, a fitted nuisance proxy without cell-type labels",
                                     tile_boundary="only tiles entirely inside the collar or entirely inside the interior contribute to that contrast",
                                     nonfinite="nonfinite statistics and infinite EB prior df serialize to null"),
                      sections=manifest, section_endpoints=measured, methods=results)
        if args.paired:
            report.update(n_paired_patients=len(patient_order), paired_patient_order=patient_order,
                          single_condition_patients=sorted(set(labels) - set(patient_order)))
            report["inference"].update(effect="within-patient case minus control after averaging each condition",
                                       randomization="joint sign flips across bands under within-patient sign symmetry; "
                                       "assignments counts distinct patterns for exact tests and draws for Monte Carlo",
                                       support="each endpoint uses patients with both stages eligible; n_case and n_ctrl "
                                       "each count these same patients")
            view["n_paired_patients"] = len(patient_order)
        write_json(args.out_json, report)
        write_json(args.explorer_json, view)
    print(f"{args.cohort_name}: {len(manifest)} sections, {len(patient_order)} patients in analysis, {len(genes)} measured genes")
    print(args.out_json)
    print(args.explorer_json)


if __name__ == "__main__":
    main()
