"""PhysWave public interface for section and patient-replicated spatial analysis."""
import numpy as np
import pandas as pd
from scipy import sparse

from .schema import Section, validate_section, UNIT_FACTORS
from .paired import paired_sign_flip_test
from .mesh import Mesh, grid_mesh, voronoi_mesh, finite_volume_mesh, boundary_masks
from .scales import wavelength_time, bandpass, scale_eligibility, validate_nugget_power
from .filters import filter_bank, apply_bank
from .composition import composition_basis, composition_bases, QuadraticForm
from .moments import (global_permutation, within_stratum, continuous_reference,
                      stratum_geometry, geometry_traces, bank_geometry, residual_basis, boundary_form,
                      run_boundary_test, poisson_debiased)
from .cohort import (analyze_cohort, aggregate_patients, patient_randomization, moderated_model,
                     nested_lmm, scale_contrast, adjust_pvalues)
from .simulate import simulate_cohort, SCENARIOS
from .pathways import signed_field, common_gene_universe

__version__ = "0.2.0"


def _grid_for(adata, section):
    if "pitch" not in adata.uns:
        raise ValueError("provide a coverage-clipped mesh or specify uns['pitch'] for a square grid")
    pitch = float(adata.uns["pitch"])*UNIT_FACTORS[adata.uns["spatial_unit"]]
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("invalid grid pitch")
    rotation = float(adata.uns.get("grid_rotation",0.))
    xy = section.coordinates
    c,s = np.cos(rotation), np.sin(rotation)
    axes = np.array([[c,s],[-s,c]])
    local = (xy-xy[0])@axes.T/pitch
    ij = np.rint(local).astype(int)
    if not np.allclose(local,ij,rtol=0,atol=1e-6) or len(np.unique(ij,axis=0))!=len(xy):
        raise ValueError("off-grid or duplicate sites; supply an explicit native mesh")
    ij -= ij.min(0)
    # Build directly on occupied sites, avoiding a potentially huge empty bounding rectangle.
    lookup = {tuple(pos):i for i,pos in enumerate(ij)}
    edges = [(i,lookup[q]) for i,(x,y) in enumerate(ij) for q in ((x+1,y),(x,y+1)) if q in lookup]
    return finite_volume_mesh(xy,np.full(len(xy),pitch**2),edges,np.ones(len(edges)),pitch=pitch,
                              unit=section.unit,grid_indices=ij[:,::-1])


def _subset(mesh, ids):
    if len(ids)==len(mesh.areas):
        return mesh
    w = sparse.triu(mesh.W[ids][:,ids],k=1,format="coo")
    return finite_volume_mesh(mesh.coordinates[ids], mesh.areas[ids], np.column_stack((w.row,w.col)),
                              w.data, pitch=mesh.pitch,unit=mesh.unit,
                              grid_indices=None if mesh.grid_indices is None else mesh.grid_indices[ids])


def analyze_section(adata, wavelengths, *, mesh=None, layer=None, counts=None, reference="auto",
                    footprint=0., min_cycles=1., tolerance=1e-9, rcond=1e-10, block_size=64,
                    trace_options=None, collar=None, interior=None, debias=False,
                    nugget_power: int | None = 2, boundary_reference=True):
    """Return tidy gene × band endpoints. X defaults to counts, named layers to linear fields.

    Supply a physical Mesh aligned to tissue observation order for native data.
    Coordinates/mesh lengths and wavelengths use micrometres or the separate
    'spacing' unit. Ineligible components do not contribute area or reference
    populations. Report unmeasured features and ineligible bands explicitly.
    Optional collar/interior masks are in tissue-row order. adjusted and boundary
    retain their raw definitions and reference moments. debiased and boundary_debiased
    subtract the common composition-adjusted nugget variance times the channel trace.
    Use nugget_power=None for uncorrected latent fields. nugget_status reports a
    zero-trace nugget independently of the raw reference status.
    """
    validate_nugget_power(nugget_power)
    section = validate_section(adata)
    mesh = _grid_for(adata,section) if mesh is None else mesh
    if (mesh.unit!=section.unit or mesh.coordinates.shape!=section.coordinates.shape or
        not np.allclose(mesh.coordinates,section.coordinates,rtol=0,atol=mesh.pitch*1e-6)):
        raise ValueError("mesh and tissue coordinates/order/units disagree")
    if (collar is None)!=(interior is None):
        raise ValueError("supply both collar and interior")
    if collar is not None:
        from .schema import boolean_mask
        collar = boolean_mask(collar,mesh.areas.shape,"collar")
        interior = boolean_mask(interior,mesh.areas.shape,"interior")
        if (collar&interior).any():
            raise ValueError("collar overlaps interior")
    if reference == "auto":
        reference = "within" if section.labels is not None else "residual"
    if reference not in ("within","residual","global","spherical","none"):
        raise ValueError("unknown reference")
    if reference=="within" and section.labels is None:
        raise ValueError("within-stratum reference requires discrete labels")
    counts = layer is None if counts is None else counts
    if debias and not counts:
        raise ValueError("Poisson debiasing requires counts")
    if block_size < 1:
        raise ValueError("positive gene block size required")
    data = adata.X if layer is None else adata.layers[layer]
    names = adata.var_names.to_numpy()
    obs_ids = np.flatnonzero(section.tissue)
    measured = np.flatnonzero(section.measured)
    waves = list(dict.fromkeys(float(v) for v in wavelengths))
    if not waves:
        raise ValueError("prespecify at least one wavelength")
    common = dict(patient_id=section.patient_id,section_id=section.section_id,unit=section.unit,
                  nugget_power=nugget_power)
    if "group" in adata.obs:
        if adata.obs.group.nunique(dropna=False)!=1:
            raise ValueError("section has inconsistent group")
        common["group"] = adata.obs.group.iloc[0]
    rows, groups = [], {}
    for ell in waves:
        eligible = scale_eligibility(mesh,ell,footprint=footprint,min_cycles=min_cycles)
        ids = np.flatnonzero(eligible[mesh.components])
        if len(ids):
            groups.setdefault(tuple(np.flatnonzero(eligible)),[]).append(ell)
        for idx in (np.flatnonzero(~section.measured) if len(ids) else range(len(names))):
            rows.append(dict(**common,gene=names[idx],wavelength=ell,area=mesh.areas[ids].sum(),
                             eligible=False,status="unmeasured" if not section.measured[idx] else "ineligible"))
    for components, scales in groups.items():
        ids = np.flatnonzero(np.isin(mesh.components,components))
        m = _subset(mesh,ids)
        bank = filter_bank(m, scales, tolerance=tolerance, nugget_power=nugget_power)
        C = section.composition[ids]
        basis = residual_basis(C,rcond=rcond) if reference in ("residual","spherical") else None
        options = {} if trace_options is None else trace_options
        projections = composition_bases(bank, C, rcond=rcond, block_size=block_size)
        boundaries = [boundary_form(p, collar[ids], interior[ids]) if collar is not None else None
                      for p in projections[:len(scales)]]
        geometries, boundary_traces = bank_geometry(projections, boundaries, **options)
        ng = geometries[-1] if nugget_power is not None else None
        plans = []
        for p, g, bf, bt in zip(projections, geometries, boundaries, boundary_traces):
            form = QuadraticForm(p)
            rg = (geometry_traces(form, **options) if g.approximate and
                  (reference in ("residual", "spherical", "global") or debias) else g)
            sg = stratum_geometry(form,section.labels[ids]) if reference=="within" else None
            bg = geometry_traces(bf,**options) if bf is not None and boundary_reference else None
            plans.append((p,form,g,rg,sg,bf,bg,bt))
        for start in range(0,len(measured),block_size):
            cols = measured[start:start+block_size]
            # Slice features before densifying. Backed arrays accept one fancy axis at a time.
            raw = data[:,cols]
            raw = raw[obs_ids[ids]]
            raw = raw.toarray() if sparse.issparse(raw) else np.asarray(raw,float)
            if not np.isfinite(raw).all():
                raise ValueError("nonfinite measured feature values; specify panel membership")
            if counts and ((raw<0).any() or (raw!=np.floor(raw)).any()):
                raise ValueError("expected nonnegative integer counts")
            y = raw/section.exposure[ids,None] if counts else raw
            filtered = apply_bank(bank, y, block_size=block_size)
            if ng is not None:
                nq = projections[-1].energies_from_filtered(filtered[-1]).adjusted
                sigma2 = nq/ng.T if ng.T > 0 else np.full_like(nq, np.nan)
            for ell,(p,form,g,rg,sg,bf,bg,bt),v in zip(scales,plans,filtered):
                e = p.energies_from_filtered(v)
                boundary_values = None if bf is None else bf.weights @ (p.residual(v)**2)
                for j,idx in enumerate(cols):
                    observed = e.adjusted[j]
                    record = dict(**common,gene=names[idx],wavelength=ell,eligible=True,area=m.area,
                                  rank=p.rank,total=e.total[j],composition=e.composition[j],
                                  adjusted=observed,status="ok",reference=reference)
                    record.update(band_trace=g.T, band_effective_df=g.effective_df,
                                  trace_approximate=g.approximate, trace_probes=g.probes)
                    if ng is not None:
                        record.update(nugget_energy=nq[j], nugget_trace=ng.T,
                                      nugget_variance=sigma2[j], nugget_effective_df=ng.effective_df,
                                      debiased=observed-sigma2[j]*g.T,
                                      nugget_status="ok" if ng.T > 0 else "not_estimable")
                    if reference=="within":
                        ref = within_stratum(y[:,j],form,geometry=sg,observed=observed)
                    elif reference=="global":
                        ref = global_permutation(y[:,j],form,rg,observed=observed)
                    elif reference in ("residual","spherical"):
                        ref = continuous_reference(y[:,j],form,C,mode=reference,geometry=rg,
                                                   basis=basis,observed=observed)
                    else:
                        ref = None
                    if ref is not None:
                        record.update(mean=ref.mean,variance=ref.variance,z=ref.z,excess=ref.excess,
                                      status=ref.status,approximate=ref.approximate)
                    if debias:
                        record["poisson_debiased"] = observed-rg.diagonal@(raw[:,j]/section.exposure[ids]**2)
                        record["approximate"] = rg.approximate
                    if collar is not None:
                        b = None if bg is None else global_permutation(y[:,j],bf,bg,observed=boundary_values[j])
                        record.update(boundary=np.nan if bf is None else boundary_values[j],
                                      boundary_trace=np.nan if bf is None else bt,
                                      boundary_mean=np.nan if b is None else b.mean,
                                      boundary_variance=np.nan if b is None else b.variance,
                                      boundary_z=np.nan if b is None else b.z,
                                      boundary_approximate=False if b is None else b.approximate,
                                      boundary_status=("not_estimable" if bf is None else
                                                       "untested" if b is None else b.status))
                        if ng is not None:
                            record["boundary_debiased"] = (np.nan if bf is None else
                                                           boundary_values[j]-sigma2[j]*bt)
                    rows.append(record)
    table = pd.DataFrame(rows)
    numeric = ["total", "composition", "adjusted", "band_trace", "band_effective_df"]
    if nugget_power is not None:
        numeric += ["debiased", "nugget_trace", "nugget_energy", "nugget_variance", "nugget_effective_df"]
    if collar is not None:
        numeric += ["boundary", "boundary_trace"]
        if nugget_power is not None:
            numeric.append("boundary_debiased")
    for column in numeric:
        if column not in table:
            table[column] = np.nan
    return table


from .benchmark import run_benchmark, benchmark_metrics

__all__ = ["paired_sign_flip_test","Section","Mesh","validate_section","grid_mesh","voronoi_mesh","finite_volume_mesh",
           "boundary_masks","wavelength_time","bandpass","scale_eligibility","filter_bank",
           "apply_bank","composition_basis","QuadraticForm","geometry_traces","global_permutation",
           "within_stratum","continuous_reference","poisson_debiased","run_boundary_test",
           "analyze_section","aggregate_patients","patient_randomization","analyze_cohort",
           "moderated_model","nested_lmm","scale_contrast","adjust_pvalues","signed_field",
           "common_gene_universe","simulate_cohort","SCENARIOS","run_benchmark","benchmark_metrics"]
