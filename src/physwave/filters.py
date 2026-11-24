"""Streaming sparse Chebyshev recurrence shared across physical scales."""
from dataclasses import dataclass, replace
import numpy as np
from scipy import sparse
from .scales import fit_polynomial, gershgorin_bound, Polynomial, nugget_polynomial
from .mesh import Mesh


def _block(mesh, values):
    x = values.toarray() if sparse.issparse(values) else np.asarray(values)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or len(x) != len(mesh.areas) or not np.isfinite(x).all():
        raise ValueError("expected finite site vector or site-by-feature block")
    return x[:, None] if x.ndim == 1 else x


def _recurrence(operator, x, polys):
    prior = x
    out = [p.coefficients[0]*x for p in polys]
    kmax = max(p.degree for p in polys)
    if kmax:
        current = operator @ x
        for k in range(1, kmax+1):
            for y, p in zip(out, polys):
                if k <= p.degree:
                    y += p.coefficients[k] * current
            if k < kmax:
                prior, current = current, 2*(operator @ current)-prior
    return out


@dataclass(frozen=True)
class BandFilter:
    mesh: Mesh
    polynomial: Polynomial
    operator: sparse.csr_matrix
    mass_factor: np.ndarray

    def apply(self, values):
        return apply_bank([self], values)[0]

    def transpose(self, values):
        return apply_bank([self], values, transpose=True)[0]


def filter_bank(mesh, wavelengths, *, nugget_power=None, **options):
    """Physical bands, optionally followed by the high-frequency nugget filter."""
    bound = gershgorin_bound(mesh.L)
    operator = ((2/bound)*mesh.L - sparse.eye(len(mesh.areas), format="csr")).tocsr() if bound else mesh.L
    factor = np.sqrt(mesh.areas / mesh.area)[:, None]
    bank = [BandFilter(mesh, fit_polynomial(ell, bound, **options), operator, factor)
            for ell in wavelengths]
    if nugget_power is not None:
        bank.append(BandFilter(mesh, nugget_polynomial(nugget_power, bound), operator, factor))
    return bank


def gram_bank(bank):
    """Filters with squared spectral responses. Left mass scaling gives F.T @ F."""
    squared = []
    for f in bank:
        c = f.polynomial.coefficients
        polynomial = replace(f.polynomial, coefficients=np.polynomial.chebyshev.chebmul(c, c))
        squared.append(replace(f, polynomial=polynomial))
    return squared


def apply_bank(filters, values, *, transpose=False, block_size=64):
    """Return one array per band, streaming input columns in bounded blocks."""
    if not filters:
        return []
    f = filters[0]
    if block_size <= 0 or any(g.mesh is not f.mesh or g.polynomial.bound != f.polynomial.bound
                              for g in filters):
        raise ValueError("a filter bank needs one mesh/bound and a positive block size")
    vector = values.ndim == 1 if hasattr(values, "ndim") else np.ndim(values) == 1
    x = values if sparse.issparse(values) else _block(f.mesh, values)
    if x.shape[0] != len(f.mesh.areas):
        raise ValueError("site count mismatch")
    outputs = [np.empty(x.shape, float) for _ in filters]
    for start in range(0, x.shape[1], block_size):
        sl = slice(start, start+block_size)
        block = _block(f.mesh, x[:, sl])
        if not transpose:
            block = f.mass_factor * block
        for out, y in zip(outputs, _recurrence(f.operator, block, [g.polynomial for g in filters])):
            out[:, sl] = f.mass_factor*y if transpose else y
    return [out[:, 0] for out in outputs] if vector else outputs
