"""One-section AnnData contract. Physical lengths are normalized to micrometres."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse

UNIT_FACTORS = {"um": 1., "µm": 1., "μm": 1., "micron": 1., "microns": 1.,
                "micrometer": 1., "micrometers": 1., "mm": 1000., "nm": .001, "spacing": 1.}


def boolean_mask(values, shape, name):
    values = np.asarray(values)
    if values.shape != shape or not np.isin(values, [False, True]).all():
        raise ValueError(f"{name} must be a Boolean mask of shape {shape}")
    return values.astype(bool)


def composition_matrix(values, n):
    c = values.toarray() if sparse.issparse(values) else np.asarray(values)
    c = np.asarray(c, dtype=float)
    if (c.ndim != 2 or c.shape[0] != n or c.shape[1] == 0 or
            not np.isfinite(c).all() or (c < 0).any() or
            not np.allclose(c.sum(1), 1, atol=1e-7, rtol=0)):
        raise ValueError("composition must be finite nonnegative linear-scale simplex rows")
    return c


@dataclass(frozen=True)
class Section:
    patient_id: object
    section_id: object
    coordinates: np.ndarray
    unit: str
    tissue: np.ndarray
    exposure: np.ndarray
    composition: np.ndarray
    labels: np.ndarray | None
    measured: np.ndarray


def validate_section(adata, *, spatial_key="spatial", composition_key="composition",
                     label_key="cell_type", unit_key="spatial_unit", exposure_key="exposure",
                     mask_key="tissue_mask", panel_key="measured"):
    """Validate one section. Absent var names and measured=False are outside its panel.

    Coordinates, exposure and composition in the returned object contain tissue rows
    only, in observation order. Exposure is mandatory for unambiguous count rates.
    """
    obs = adata.obs
    ids = []
    for key in ("patient_id", "section_id"):
        if key not in obs or obs[key].isna().any() or obs[key].nunique() != 1:
            raise ValueError(f"one nonmissing {key} is required per section")
        ids.append(obs[key].iloc[0])
    if not adata.var_names.is_unique or not adata.obs_names.is_unique:
        raise ValueError("duplicate observation or feature identifiers")
    n = adata.n_obs
    mask = boolean_mask(obs[mask_key] if mask_key in obs else np.ones(n), (n,), mask_key)
    if not mask.any():
        raise ValueError("empty tissue")
    unit = adata.uns.get(unit_key)
    if unit not in UNIT_FACTORS:
        raise ValueError("unknown or missing coordinate unit")
    coords = np.asarray(adata.obsm[spatial_key], dtype=float)[mask] * UNIT_FACTORS[unit]
    if coords.shape != (int(mask.sum()), 2) or not np.isfinite(coords).all():
        raise ValueError("two finite spatial coordinates required per tissue site")
    exposure = np.asarray(obs[exposure_key], dtype=float)[mask]
    if not np.isfinite(exposure).all() or (exposure <= 0).any():
        raise ValueError("tissue exposures must be finite and positive")
    labels = None
    if label_key in obs:
        labels = obs[label_key].to_numpy()[mask]
        if pd.isna(labels).any():
            raise ValueError("missing cell type")
    if composition_key in adata.obsm:
        raw = adata.obsm[composition_key]
        raw = raw.to_numpy() if isinstance(raw, pd.DataFrame) else raw
        c = composition_matrix(raw[mask], len(coords))
    elif labels is not None:
        codes, types = pd.factorize(labels)
        c = np.eye(len(types))[codes]
    else:
        raise ValueError("composition proportions or discrete cell types are required")
    p = adata.n_vars
    measured = boolean_mask(adata.var[panel_key] if panel_key in adata.var else np.ones(p),
                            (p,), panel_key)
    return Section(*ids, coords, "spacing" if unit == "spacing" else "um",
                   mask, exposure, c, labels, measured)
