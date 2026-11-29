"""Geometry of classic 55-µm Visium spots on a 100-µm hexagonal lattice."""
import numpy as np


PITCH_UM = 100.0
FOOTPRINT_UM = 55.0


def visium_edges(obs):
    ij = obs[["array_row", "array_col"]].to_numpy(float)
    if not np.isfinite(ij).all() or (ij != np.rint(ij)).any() or len(np.unique(ij, axis=0)) != len(ij):
        raise ValueError("Visium array indices must be unique integer pairs")
    lookup = {tuple(k): i for i, k in enumerate(ij.astype(int))}
    pairs = [(i, lookup[k]) for (r, c), i in lookup.items()
             for k in ((r, c+2), (r+1, c+1), (r+1, c-1)) if k in lookup]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def calibrate_registered_positions(positions, x_column, y_column):
    """Calibrate image coordinates using observed array neighbours before the tissue mask."""
    pixels = positions[[x_column, y_column]].to_numpy(dtype=float)
    edges = visium_edges(positions)
    if not len(edges) or not np.isfinite(pixels).all():
        raise ValueError("Registered Visium coordinates require finite pixels and adjacent array sites")
    lengths = np.linalg.norm(pixels[edges[:, 0]] - pixels[edges[:, 1]], axis=1)
    if (lengths <= 0).any():
        raise ValueError("Coincident registered Visium neighbours")
    median_pixels = float(np.median(lengths))
    factor = PITCH_UM / median_pixels
    return pixels * factor, {
        "obsm_spatial_units": "micrometres", "microns_per_pixel": factor,
        "nominal_pitch_um": PITCH_UM, "spot_footprint_um": FOOTPRINT_UM,
        "neighbor_edges": len(edges), "median_neighbor_pixels": median_pixels,
        "conversion": "100 um / median registered pixel distance between hexagonal array neighbours",
        "pixel_axes": [x_column, y_column],
    }
