"""Band-space projections and matrix-free quadratic forms."""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from .filters import BandFilter, apply_bank


@dataclass(frozen=True)
class Energies:
    total: np.ndarray
    composition: np.ndarray
    adjusted: np.ndarray


@dataclass(frozen=True)
class Projection:
    band: BandFilter
    U: np.ndarray
    V: np.ndarray
    rcond: float

    @property
    def rank(self):
        return self.U.shape[1]

    @property
    def saturated(self):
        # Each component supplies a known constant null direction of F.
        return self.rank == len(self.band.mesh.areas)-int(self.band.mesh.components.max())-1

    def residual(self, filtered):
        return filtered - self.U @ (self.U.T @ filtered)

    def energies_from_filtered(self, v):
        if self.saturated:
            total = np.sum(v*v, axis=0)
            return Energies(total, total, np.zeros_like(total))
        scores = self.U.T @ v
        return Energies(np.sum(v*v, axis=0), np.sum(scores*scores, axis=0),
                        np.sum((v-self.U@scores)**2, axis=0))

    def energies(self, y):
        return self.energies_from_filtered(self.band.apply(y))


def composition_basis(band, C, *, rcond=1e-10):
    p, = composition_bases([band], C, rcond=rcond, block_size=64)
    return Projection(band, p.U, p.V, rcond)


class _BankProjection(Projection):
    """Defer the adjoint until reference geometry needs it."""

    @cached_property
    def V(self):
        return self.band.transpose(self.U)

    def cache_adjoint(self, values):
        object.__setattr__(self, "V", values)

    def __init__(self, band, u, rcond):
        object.__setattr__(self, "band", band)
        object.__setattr__(self, "U", u)
        object.__setattr__(self, "rcond", rcond)


def composition_bases(bank, C, *, rcond, block_size):
    """Project every band (including the nugget) from one recurrence on C."""
    C = np.asarray(C, float)
    if (C.ndim != 2 or len(C) != len(bank[0].mesh.areas) or
            not np.isfinite(C).all() or not 0 <= rcond < 1):
        raise ValueError("invalid composition design or rcond")
    components = bank[0].mesh.components
    _, first = np.unique(components, return_index=True)
    filtered = apply_bank(bank, C - C[first[components]], block_size=block_size)
    projections = []
    for band, fc in zip(bank, filtered):
        u, s, _ = np.linalg.svd(fc, full_matrices=False)
        projections.append(_BankProjection(band, u[:, s > (rcond*s[0] if len(s) else 0.)], rcond))
    return projections


@dataclass(frozen=True)
class QuadraticForm:
    projection: Projection
    channel: str = "adjusted"
    weights: np.ndarray | None = None

    def __post_init__(self):
        if self.channel not in ("adjusted", "composition", "total", "boundary"):
            raise ValueError("unknown energy channel")
        if self.channel == "boundary":
            w = np.asarray(self.weights, float)
            if w.shape != (self.n,) or not np.isfinite(w).all():
                raise ValueError("invalid collar weights")
            object.__setattr__(self, "weights", w)

    @property
    def n(self):
        return len(self.projection.band.mesh.areas)

    def apply(self, x):
        p = self.projection
        if self.channel in ("adjusted", "boundary") and p.saturated:
            return np.zeros_like(x, dtype=float)
        if self.channel == "composition":
            return p.V @ (p.V.T @ x)
        y = p.band.apply(x)
        if self.channel in ("boundary", "adjusted"):
            y = p.residual(y)
        if self.channel == "boundary":
            y = p.residual(y*self.weights if y.ndim == 1 else y*self.weights[:, None])
        return p.band.transpose(y)

    def energy(self, x):
        x = np.asarray(x, float)
        return np.sum(x*self.apply(x), axis=0)
