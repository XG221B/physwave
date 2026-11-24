"""Float64 finite-population moments and matrix-free geometry preprocessing."""
from dataclasses import dataclass
from itertools import permutations
from functools import cached_property
import numpy as np
from .composition import QuadraticForm
from .filters import apply_bank, gram_bank
from .schema import boolean_mask


@dataclass(frozen=True)
class Geometry:
    T: float
    H: float
    diagonal: np.ndarray | None
    approximate: bool = False
    probes: int = 0

    @cached_property
    def D(self):
        if self.diagonal is None:
            raise ValueError("reference moments require a diagonal estimate")
        return float(self.diagonal @ self.diagonal)

    @property
    def effective_df(self):
        """Satterthwaite degrees of freedom of a positive quadratic form."""
        return self.T**2/self.H if self.H > 0 and self.T > 0 else np.nan


def _sketched_bank_geometry(projections, boundaries, probes, seed, block_size):
    """Shared Hutch++ range and independent signs for the squared Frobenius norm.

    For the weighted probe frames X and Y, E[XX.T] = E[YY.T] = I (for X
    conditionally on Q). Thus ||RFX||_F^2 estimates tr(B), and
    ||(RFX).T RFY||_F^2 estimates tr(B^2). No nugget adjoint is needed.
    """
    if probes < 6:
        raise ValueError("Hutch++ requires at least six probes")
    bank = [p.band for p in projections]
    n = len(bank[0].mesh.areas)
    rng = np.random.default_rng(seed)
    k = min(n, probes//3)
    def signs(cols):
        return rng.choice([-1., 1.], size=(n, cols))
    # An arbitrary independent range is valid for every band. Using the
    # first physical band keeps the sketch and its cost fixed across modes.
    q = np.linalg.qr(QuadraticForm(projections[0]).apply(signs(k)), mode="reduced")[0]
    z = signs(probes-2*k)
    x = np.column_stack((q, (z-q@(q.T@z))/np.sqrt(z.shape[1])))
    y = signs(probes)/np.sqrt(probes)
    fx = apply_bank(bank, x, block_size=block_size)
    fy = apply_bank(bank, y, block_size=block_size)
    geometries, traces = [], np.full(len(boundaries), np.nan)
    for j, (p, a, b) in enumerate(zip(projections, fx, fy)):
        a, b = p.residual(a), p.residual(b)
        square = a*a
        cross = a.T @ b
        t, h = (0., 0.) if p.saturated else (square.sum(), np.vdot(cross, cross))
        # Full reference diagonals, when requested, come from geometry_traces.
        geometries.append(Geometry(t, h, None, True, x.shape[1]+probes+k))
        if j < len(boundaries) and boundaries[j] is not None:
            traces[j] = 0. if p.saturated else boundaries[j].weights @ square.sum(axis=1)
    return geometries, traces


def bank_geometry(projections, boundaries, *, mode="exact", max_colors=256,
                  probes=48, seed=0, block_size=32, small_n=32):
    """Integrate section operators with common probes and bounded identity blocks.

    Pass one obtains diagonals and the exact adjoint V from U.T F. Pass two
    uses B e_i = D h(L)^2 D e_i - V V[i].T, including for nearly saturated
    composition designs. Neither pass increases its polynomial degree when
    the appended nugget degree is within the physical bank's maximum.
    """
    if mode not in ("auto", "exact", "hutch++") or min(block_size, max_colors, probes) < 1:
        raise ValueError("invalid geometry options")
    bank = [p.band for p in projections]
    n = len(bank[0].mesh.areas)
    if mode == "hutch++" or (mode == "auto" and n > max_colors):
        return _sketched_bank_geometry(projections, boundaries, probes, seed, block_size)
    if n <= small_n:
        values = apply_bank(bank, np.eye(n), block_size=block_size)
        geometries, traces = [], np.full(len(boundaries), np.nan)
        for j, (p, f) in enumerate(zip(projections, values)):
            p.cache_adjoint(f.T @ p.U)
            residual = np.zeros_like(f) if p.saturated else p.residual(f)
            square = residual*residual
            diagonal = square.sum(axis=0)
            b = residual.T @ residual
            geometries.append(Geometry(diagonal.sum(), np.vdot(b, b), diagonal, False, n))
            if j < len(boundaries) and boundaries[j] is not None:
                traces[j] = boundaries[j].weights @ square.sum(axis=1)
        return geometries, traces
    diagonals = np.zeros((len(bank), n))
    adjoints = [np.empty_like(p.U) for p in projections]
    norms = np.zeros(len(bank))
    traces = np.zeros(len(boundaries))

    def coordinates():
        for start in range(0, n, block_size):
            ids = np.arange(start, min(n, start+block_size))
            x = np.zeros((n, len(ids)))
            x[ids, np.arange(len(ids))] = 1.
            yield ids, x

    for ids, x in coordinates():
        values = apply_bank(bank, x, block_size=block_size)
        for j, (p, v) in enumerate(zip(projections, values)):
            scores = p.U.T @ v
            adjoints[j][ids] = scores.T
            if p.saturated:
                continue
            square = (v - p.U @ scores)**2
            diagonals[j, ids] = square.sum(axis=0)
            if j < len(boundaries) and boundaries[j] is not None:
                traces[j] += boundaries[j].weights @ square.sum(axis=1)
    for p, v in zip(projections, adjoints):
        p.cache_adjoint(v)
    grams = gram_bank(bank)
    for ids, x in coordinates():
        values = apply_bank(grams, x, block_size=block_size)
        for j, (p, gf) in enumerate(zip(projections, values)):
            if not p.saturated:
                bx = p.band.mass_factor*gf - p.V @ p.V[ids].T
                norms[j] += np.vdot(bx, bx)
    return [Geometry(d.sum(), h, d, False, n) for d, h in zip(diagonals, norms)], traces


@dataclass(frozen=True)
class Reference:
    observed: float
    mean: float
    variance: float
    z: float
    status: str
    approximate: bool = False

    @property
    def excess(self):
        return self.observed-self.mean


def _reference(obs, mu, var, magnitude, approximate=False):
    tol = 256*np.finfo(float).eps*max(abs(magnitude), abs(var))
    if var < -tol and not approximate:
        raise ArithmeticError(f"materially negative permutation variance {var:.6g}")
    if var <= tol:
        return Reference(float(obs), float(mu), max(0., float(var)), np.nan,
                         "not_estimable", approximate)
    return Reference(float(obs), float(mu), float(var), float((obs-mu)/np.sqrt(var)),
                     "ok", approximate)


def _colors(mesh, radius, max_colors=None):
    n = len(mesh.areas)
    if mesh.grid_indices is not None:
        _, codes = np.unique(mesh.grid_indices % (radius+1), axis=0, return_inverse=True)
        return codes if max_colors is None or codes.max() < max_colors else None
    codes = np.full(n, -1)
    graph = mesh.W
    for i in range(n):
        seen, frontier = {i}, {i}
        for _ in range(radius):
            frontier = {j for k in frontier for j in graph.indices[
                graph.indptr[k]:graph.indptr[k+1]]} - seen
            if not frontier:
                break
            seen.update(frontier)
        used = set(codes[list(seen)])
        c = 0
        while c in used:
            c += 1
        if max_colors is not None and c >= max_colors:
            return None
        codes[i] = c
    return codes


def _hutchpp(apply, n, probes, rng):
    """Hutch++ with a diagonal estimator of the projected residual."""
    if probes < 6:
        raise ValueError("Hutch++ requires at least six probes")
    k = min(n, probes//3)
    signs = lambda cols: rng.choice([-1., 1.], size=(n, cols))
    q = np.linalg.qr(apply(signs(k)), mode="reduced")[0]
    aq = apply(q)
    diag = np.sum(q*(2*aq-q@(q.T@aq)), axis=1)
    g = signs(probes-2*k)
    rem = apply(g-q@(q.T@g))
    return diag + np.mean(g*(rem-q@(q.T@rem)), axis=1)


def _localized(form):
    p = form.projection
    f, u, v = p.band, p.U, p.V
    if form.channel == "composition":
        return None, v, np.eye(p.rank)
    if form.channel == "boundary":
        w = form.weights[:, None]
        wu = w*u
        factors = np.column_stack((v, f.transpose(wu)))
        eye = np.eye(p.rank)
        core = np.block([[u.T@wu, -eye], [-eye, np.zeros_like(eye)]])
        return lambda x: f.transpose(w*f.apply(x)), factors, core
    if form.channel == "total":
        v = v[:, :0]
    return lambda x: f.transpose(f.apply(x)), v, -np.eye(v.shape[1])


def geometry_traces(form, *, mode="exact", small_n=32, max_colors=256,
                    probes=48, seed=0, block_size=32):
    """Trace of B, trace of B², and diag(B); auto uses Hutch++ above the colour budget.

    Only the finite-propagation part is colored. The global low-rank projection
    is incorporated algebraically, also for the signed boundary contrast.
    """
    if mode not in ("exact", "auto", "hutch++") or block_size < 1 or max_colors < 1:
        raise ValueError("invalid probing configuration")
    n = form.n
    if form.channel in ("adjusted", "boundary") and form.projection.saturated:
        return Geometry(0., 0., np.zeros(n))
    local, v, core = _localized(form)
    diag = np.zeros(n)
    h, count, approx = 0., 0, False
    if local is not None:
        mesh = form.projection.band.mesh
        if mode == "hutch++":
            codes = None
        elif n <= small_n and (mode == "exact" or n <= max_colors):
            codes = np.arange(n)
        else:
            codes = _colors(mesh, 4*form.projection.band.polynomial.degree,
                            max_colors if mode == "auto" else None)
        if codes is None:
            rng = np.random.default_rng(seed)
            diag = _hutchpp(local, n, probes, rng)
            h = _hutchpp(lambda x: local(local(x)), n, probes, rng).sum()
            approx, count = True, 2*probes
        else:
            count = int(codes.max())+1
            for j in range(0, count, block_size):
                colors = np.arange(j, min(count, j+block_size))
                indicators = codes[:, None] == colors
                cols = local(indicators.astype(float))
                rows = np.flatnonzero((codes >= j) & (codes < j+len(colors)))
                diag[rows] = cols[rows, codes[rows]-j]
                h += np.sum(cols*cols)
    if v.shape[1]:
        vc = v@core
        diag += np.sum(vc*v, axis=1)
        gram = core@(v.T@v)
        correction = np.sum(gram*gram.T)
        base_norm = h
        h += correction
        if local is not None:
            h += 2*np.sum(vc*local(v))
            if not approx and h < 1e-7*(abs(base_norm)+abs(correction)):
                # Near-total cancellation destroys relative accuracy in the update.
                # Probe the actual projected operator in bounded blocks only here.
                h = 0.
                for j in range(0,n,block_size):
                    ids = np.arange(j,min(n,j+block_size))
                    probes_block = np.zeros((n,len(ids)))
                    probes_block[ids,np.arange(len(ids))] = 1.
                    r = form.projection.residual(form.projection.band.apply(probes_block))
                    diag[ids] = np.sum(r*r if form.weights is None else form.weights[:,None]*r*r, axis=0)
                    h += np.sum(form.apply(probes_block)**2)
                count += n
    return Geometry(float(diag.sum()), float(h), diag, approx, count)


def _global_values(centered, trace, h, d):
    n = len(centered)
    squares = centered*centered
    s2, s4 = squares.sum(), squares@squares
    mu = s2*trace/(n-1)
    f2 = n*(n-1)
    a, b = s4/n, -s4/f2
    c = (s2*s2-s4)/f2
    d3 = (2*s4-s2*s2)/(f2*(n-2))
    e = (3*s2*s2-6*s4)/(f2*(n-2)*(n-3))
    term1 = (trace*trace+2*h)*(c-2*d3+e)
    term2 = d*(a-4*b-3*c+12*d3-6*e)
    return mu, term1+term2-mu*mu, abs(term1)+abs(term2)+mu*mu


def _vector(y, n):
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("expected a finite tissue vector")
    return y


def global_permutation(y, form, geometry=None, *, observed=None):
    x = _vector(y, form.n)
    x = x-x[0]
    x -= x.mean()
    obs = form.energy(x) if observed is None else observed
    if form.n < 4:
        values = form.energy(np.array(list(permutations(x))).T)
        return _reference(obs, values.mean(), values.var(), np.mean(values**2))
    g = geometry if geometry is not None else geometry_traces(form)
    mu, var, mag = _global_values(x, g.T, g.H, g.D)
    return _reference(obs, mu, var, mag, g.approximate)


@dataclass(frozen=True)
class StratumGeometry:
    indices: tuple
    traces: np.ndarray
    diag_squares: np.ndarray
    block_norms: np.ndarray
    tiny: tuple


def stratum_geometry(form, labels, *, block_size=32):
    """Exact streamed block Frobenius norms, computed once across all features."""
    labels = np.asarray(labels)
    if labels.shape != (form.n,) or block_size < 1:
        raise ValueError("invalid stratum labels or block size")
    _, codes = np.unique(labels, return_inverse=True)
    indices = tuple(np.flatnonzero(codes == j) for j in range(codes.max()+1))
    k = len(indices)
    traces, d, h = np.zeros(k), np.zeros(k), np.zeros((k,k))
    tiny = []
    for t, ids in enumerate(indices):
        small = np.empty((len(ids),len(ids))) if len(ids) < 4 else None
        row_sums = np.zeros(form.n)
        for start in range(0, len(ids), block_size):
            pos = ids[start:start+block_size]
            probe = np.zeros((form.n, len(pos)))
            probe[pos, np.arange(len(pos))] = 1
            cols = form.apply(probe)
            row_sums += cols.sum(1)
            diag = cols[pos, np.arange(len(pos))]
            traces[t] += diag.sum()
            d[t] += diag@diag
            h[:,t] += np.bincount(codes, weights=np.sum(cols**2, axis=1), minlength=k)
            if small is not None:
                small[:, start:start+len(pos)] = cols[ids]
        # Scale the null check to the unprojected operator, including a band
        # completely spanned by the design.
        bound = max(form.projection.band.mass_factor.ravel())**2
        if np.linalg.norm(row_sums) > 1e-10*bound*np.sqrt(len(ids)):
            raise ValueError("quadratic form must annihilate every stratum indicator")
        tiny.append(small)
    return StratumGeometry(indices, traces, d, h, tuple(tiny))


def within_stratum(y, form, labels=None, *, geometry=None, observed=None):
    g = stratum_geometry(form, labels) if geometry is None else geometry
    y = _vector(y, form.n)
    mu, var, mag = 0., 0., 0.
    variances = []
    for t, ids in enumerate(g.indices):
        x = y[ids]-y[ids[0]]
        x -= x.mean()
        variances.append(x@x/(len(x)-1) if len(x)>1 else 0.)
        if len(x) < 4:
            p = np.array(list(permutations(x)))
            q = np.sum((p@g.tiny[t])*p, axis=1)
            m, v, scale = q.mean(), q.var(), np.mean(q*q)
        else:
            m, v, scale = _global_values(x, g.traces[t], g.block_norms[t,t], g.diag_squares[t])
        mu, var, mag = mu+m, var+v, mag+scale
    cross = 4*np.sum(np.triu(g.block_norms*np.outer(variances,variances), 1))
    return _reference(form.energy(y) if observed is None else observed, mu, var+cross, mag+cross)


def residual_basis(C, *, rcond=1e-10):
    c = np.asarray(C, float)
    design = np.column_stack((np.ones(len(c)), c))
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    return u[:, s > rcond*s[0]]


def continuous_reference(y, form, C, *, mode="residual", geometry=None, basis=None,
                         observed=None):
    """Condition on the empirical residual values or their norm in the design complement."""
    if mode not in ("residual", "spherical"):
        raise ValueError("unknown continuous reference")
    x = _vector(y, form.n)
    u = residual_basis(C) if basis is None else basis
    r = x-u@(u.T@x)
    if np.linalg.norm(r) <= 64*np.finfo(float).eps*np.linalg.norm(x):
        r = np.zeros_like(x)
    if not r.any():
        return Reference(0. if observed is None else float(observed), 0., 0., np.nan,
                         "not_estimable", bool(geometry is not None and geometry.approximate))
    if mode == "residual":
        return global_permutation(r, form, geometry, observed=observed)
    obs = form.energy(r) if observed is None else observed
    q = form.n-u.shape[1]
    g = geometry if geometry is not None else geometry_traces(form)
    # The spherical formula is defined only on a design-annihilating form.
    if u.size and np.linalg.norm(form.apply(u)) > 1e-9*max(form.projection.band.mass_factor.ravel())**2*np.sqrt(u.shape[1]):
        raise ValueError("spherical reference requires a design-annihilating form")
    if q == 0:
        return _reference(obs, 0., 0., 0., g.approximate)
    norm2 = r@r
    mu = norm2*g.T/q
    factor = 2*norm2**2/(q*(q+2))
    return _reference(obs, mu, factor*(g.H-g.T**2/q), factor*(abs(g.H)+g.T**2/q),
                      g.approximate)


def poisson_debiased(counts, exposure, form, geometry=None):
    y, e = _vector(counts, form.n), _vector(exposure, form.n)
    if (y < 0).any() or (y != np.floor(y)).any() or (e <= 0).any():
        raise ValueError("nonnegative integer counts and positive known exposures required")
    g = geometry if geometry is not None else geometry_traces(form)
    return float(form.energy(y/e) - g.diagonal@(y/e**2))


def boundary_form(projection, collar, interior):
    a = projection.band.mesh.areas
    c = boolean_mask(collar, a.shape, "collar")
    i = boolean_mask(interior, a.shape, "interior")
    if (c&i).any():
        raise ValueError("collar and interior overlap")
    if not c.any() or not i.any():
        return None
    w = a.sum()*(c/a[c].sum()-i/a[i].sum())
    return QuadraticForm(projection, "boundary", w)


def run_boundary_test(y, projection, collar, interior):
    form = boundary_form(projection, collar, interior)
    if form is None:
        return Reference(np.nan, np.nan, np.nan, np.nan, "not_estimable")
    return global_permutation(y, form)
