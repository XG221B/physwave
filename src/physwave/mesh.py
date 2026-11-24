"""Physical finite volumes. Coordinates always refer to cell centres."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import Delaunay, QhullError, cKDTree
from .schema import boolean_mask


@dataclass(frozen=True)
class Mesh:
    coordinates: np.ndarray
    areas: np.ndarray
    W: sparse.csr_matrix
    S: sparse.csr_matrix
    L: sparse.csr_matrix
    components: np.ndarray
    pitch: float
    unit: str
    grid_indices: np.ndarray | None = None

    @property
    def M(self):
        return sparse.diags(self.areas, format="csr")

    @property
    def area(self):
        return float(self.areas.sum())


def finite_volume_mesh(coordinates, areas, edges, weights, *, pitch, unit="um", grid_indices=None):
    xy, a = np.asarray(coordinates, float), np.asarray(areas, float)
    n = len(a)
    if (a.shape != (n,) or n == 0 or (a <= 0).any() or not np.isfinite(a).all() or
            xy.shape != (n, 2) or not np.isfinite(xy).all() or
            not np.isfinite(pitch) or pitch <= 0 or unit not in ("um", "spacing")):
        raise ValueError("invalid finite-volume geometry, pitch or units")
    edges = np.asarray(edges).reshape(-1, 2)
    if edges.size and (edges.dtype.kind not in "iu" or edges.min() < 0 or edges.max() >= n):
        raise ValueError("invalid edge indices")
    i, j = edges.astype(int).T
    w = np.asarray(weights, float)
    if w.shape != i.shape or (w <= 0).any() or not np.isfinite(w).all() or (i == j).any():
        raise ValueError("invalid face weights")
    graph = sparse.csr_matrix((w, (i, j)), shape=(n, n))
    graph = (graph + graph.T).tocsr()
    stiffness = sparse.diags(np.asarray(graph.sum(1)).ravel()) - graph
    inv = sparse.diags(1 / np.sqrt(a))
    lap = (inv @ stiffness @ inv).tocsr()
    return Mesh(xy, a, graph, stiffness.tocsr(), lap, connected_components(graph)[1],
                float(pitch), unit, grid_indices)


def grid_mesh(mask, pitch, *, origin=(0., 0.), rotation=0., unit="um"):
    """Row-major active cells; origin is centre of cell (0,0), rotation in radians."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be two dimensional")
    mask = boolean_mask(mask, mask.shape, "grid")
    rc = np.argwhere(mask)
    ids = np.full(mask.shape, -1)
    ids[mask] = np.arange(len(rc))
    faces = []
    for u, v in [(ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])]:
        valid = (u >= 0) & (v >= 0)
        faces.append(np.column_stack((u[valid], v[valid])))
    edges = np.concatenate(faces)
    c, s = np.cos(rotation), np.sin(rotation)
    xy = rc[:, ::-1] @ np.array([[c, s], [-s, c]]) * pitch + np.asarray(origin)
    return finite_volume_mesh(xy, np.full(len(rc), float(pitch)**2), edges,
                              np.ones(len(edges)), pitch=pitch, unit=unit, grid_indices=rc)


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _area(poly):
    if len(poly) < 3:
        return 0.
    p = poly - poly[0]
    return abs(_cross(p, np.roll(p, -1, axis=0)).sum()) / 2


def _clip(poly, midpoint, normal):
    """Clip an oriented ring to a half-plane; signed-area cancellation handles indentations."""
    if len(poly) == 0:
        return poly
    d = (poly - midpoint) @ normal
    inside = d <= 0
    if inside.all():
        return poly
    if not inside.any():
        return poly[:0]
    result = []
    for i in range(len(poly)):
        j = i - 1
        if inside[i] != inside[j]:
            result.append(poly[j] + (poly[i] - poly[j]) * (d[j] / (d[j] - d[i])))
        if inside[i]:
            result.append(poly[i])
    return np.asarray(result)


def _inside(points, ring):
    x, y = np.asarray(points).T
    inside = np.zeros(len(x), bool)
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        if b[1] != a[1]:
            inside ^= ((a[1] > y) != (b[1] > y)) & (
                x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    return inside


def _on_ring(points, ring):
    """Numerically closed ring membership for cells centred on a coverage edge."""
    tol = 64*np.finfo(float).eps*np.max(np.ptp(ring, axis=0))
    on = np.zeros(len(points), bool)
    for a,b in zip(ring, np.roll(ring,-1,axis=0)):
        edge = b-a
        length = np.linalg.norm(edge)
        if length == 0:
            continue
        delta = points-a
        along = delta @ (edge/length)
        on |= ((np.abs(_cross(delta,edge/length)) <= tol) &
               (along >= -tol) & (along <= length+tol))
    return on


def _face_length(cell, mid, normal, rings, tol):
    on = cell[np.abs((cell - mid) @ normal) <= tol]
    if len(on) < 2:
        return 0.
    direction = np.array([-normal[1], normal[0]])
    lo, hi = np.min((on - mid) @ direction), np.max((on - mid) @ direction)
    if hi - lo <= tol:
        return 0.
    cuts = [lo, hi]
    for ring in rings:
        v = ring - mid
        a = v @ normal
        b = np.roll(a, -1)
        t = v @ direction
        cuts.extend(t[np.abs(a) <= tol])
        cross = (a < 0) != (b < 0)
        cuts.extend((t + np.divide(a, a-b, out=np.zeros_like(a), where=a!=b)
                     * (np.roll(t, -1)-t))[cross])
    knots = np.unique(np.clip(cuts, lo, hi))
    samples = mid + np.outer((knots[1:] + knots[:-1]) / 2, direction)
    active = np.ones(len(samples), bool)
    for side in (-1, 1):
        side_points = samples + side * tol * normal
        active &= _inside(side_points, rings[0])
        for hole in rings[1:]:
            active &= ~_inside(side_points, hole)
    return float(np.diff(knots)[active].sum())


def _neighbours(x):
    n = len(x)
    adj = [set() for _ in range(n)]
    try:
        tri = Delaunay(x)
        if len(np.unique(tri.simplices)) != n:
            raise QhullError("degenerate triangulation")
        ptr, idx = tri.vertex_neighbor_vertices
        return [idx[ptr[i]:ptr[i+1]] for i in range(n)]
    except QhullError:
        # Collinear sites have two nearest neighbours along the line. For a
        # numerical triangulation failure use all exact bisector constraints.
        if n > 1 and np.linalg.matrix_rank(x - x[0]) == 1:
            order = np.argsort(x[:, np.ptp(x, axis=0).argmax()])
            for i, j in zip(order, order[1:]):
                adj[i].add(j)
                adj[j].add(i)
            return adj
        return [np.delete(np.arange(n), i) for i in range(n)]


def voronoi_mesh(coordinates, outer=None, *, holes=(), regions=None, unit="um",
                 min_area=0., pitch=None):
    """Clip Voronoi cells to known polygon rings. Regions are disjoint (outer, holes) pairs.

    A rectangular outer may be supplied as (xmin,ymin,xmax,ymax). Disconnected
    acquisition pieces must be separate regions. Coincident sites and cells below
    the numerical or requested area floor are reported, never silently merged.
    """
    xy = np.asarray(coordinates, float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all()
            or len(np.unique(xy, axis=0)) != len(xy)):
        raise ValueError("expected finite, distinct 2-D sites")
    if not np.isfinite(min_area) or min_area < 0:
        raise ValueError("invalid minimum cell area")
    if regions is None:
        regions = [(outer, holes)]
    elif outer is not None or len(holes):
        raise ValueError("supply either outer/holes or regions")
    a = np.zeros(len(xy))
    edges, weights, spacings = [], [], []
    for boundary, voids in regions:
        ring = np.asarray(boundary, float)
        if ring.shape == (4,):
            x0, y0, x1, y1 = ring
            if x1 <= x0 or y1 <= y0:
                raise ValueError("empty rectangle")
            ring = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        rings = [ring, *(np.asarray(v, float) for v in voids)]
        if any(r.ndim != 2 or r.shape[1] != 2 or not np.isfinite(r).all() or
               _area(r) <= 0 for r in rings):
            raise ValueError("invalid coverage polygon")
        keep = _inside(xy, ring) | _on_ring(xy, ring)
        for v in rings[1:]:
            keep &= ~_inside(xy, v) | _on_ring(xy, v)
        ids = np.flatnonzero(keep)
        if not len(ids) or (a[ids] > 0).any():
            raise ValueError("empty or overlapping coverage regions")
        # Translate before clipping to protect small cells with large stage offsets.
        origin = ring[0]
        rings = [r-origin for r in rings]
        x = xy[ids] - origin
        lo, hi = rings[0].min(0), rings[0].max(0)
        scale = float(np.max(hi-lo))
        tol = 64 * np.finfo(float).eps * scale
        box = np.array([lo, [hi[0],lo[1]], hi, [lo[0],hi[1]]])
        if len(x) > 1:
            spacings.extend(cKDTree(x).query(x, k=2)[0][:, 1])
        for i, neighbours in enumerate(_neighbours(x)):
            cell = box
            pieces = rings.copy()
            faces = []
            for j in sorted(neighbours):
                delta = x[j] - x[i]
                dist = np.linalg.norm(delta)
                mid, normal = x[i] + delta/2, delta/dist
                cell = _clip(cell, mid, normal)
                pieces = [_clip(p, mid, normal) for p in pieces]
                if i < j:
                    faces.append((j, mid, normal, dist))
            area = _area(pieces[0]) - sum(_area(p) for p in pieces[1:])
            if area <= max(min_area, tol**2):
                raise ValueError(f"degenerate or tiny clipped cell at site {ids[i]}")
            a[ids[i]] = area
            for j, mid, normal, dist in faces:
                length = _face_length(cell, mid, normal, rings, tol)
                if length > tol:
                    edges.append((ids[i], ids[j]))
                    weights.append(length / dist)
        expected = _area(rings[0])-sum(_area(v) for v in rings[1:])
        if not np.isclose(a[ids].sum(),expected,rtol=1e-10,atol=tol*scale):
            raise ArithmeticError("clipped cells do not partition the supplied coverage area")
    if np.any(a == 0):
        raise ValueError("sites outside coverage or inside holes")
    if pitch is None:
        pitch = np.median(spacings) if spacings else np.sqrt(np.median(a))
    return finite_volume_mesh(xy, a, edges, weights, pitch=pitch, unit=unit)


def boundary_masks(mesh, biological, width, *, acquisition=None):
    """Graph-distance collar from annotated sites. Acquisition collar is excluded from both sets."""
    n = len(mesh.areas)
    bio = boolean_mask(biological, (n,), "biological")
    acq = np.zeros(n, bool) if acquisition is None else boolean_mask(acquisition, (n,), "acquisition")
    if not np.isfinite(width) or width < 0:
        raise ValueError("invalid collar width")
    graph = mesh.W.tocoo()
    dist = np.linalg.norm(mesh.coordinates[graph.row] - mesh.coordinates[graph.col], axis=1)
    graph = sparse.csr_matrix((dist, (graph.row, graph.col)), shape=(n,n))
    def reach(seed):
        if not seed.any():
            return np.zeros(n, bool)
        return dijkstra(graph, indices=np.flatnonzero(seed), min_only=True) <= width
    excluded = reach(acq)
    collar = reach(bio & ~acq) & ~excluded if width else np.zeros(n, bool)
    return collar, ~excluded & ~collar
