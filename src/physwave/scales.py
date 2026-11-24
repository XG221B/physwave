"""Physical scale calibration and double-precision Chebyshev approximation."""
from dataclasses import dataclass
import numpy as np
from scipy.fft import dct
from scipy.spatial import ConvexHull, QhullError


def wavelength_time(wavelength):
    ell = np.asarray(wavelength, float)
    if not np.isfinite(ell).all() or (ell <= 0).any():
        raise ValueError("wavelengths must be positive and finite")
    return (ell / (2*np.pi))**2


def bandpass(lam, wavelength):
    x = wavelength_time(wavelength) * np.asarray(lam, float)
    return x * np.exp(1-x)


def gershgorin_bound(L):
    bound = float(np.max(np.asarray(abs(L).sum(axis=1))))
    return np.nextafter(bound, np.inf) if bound else 0.


@dataclass(frozen=True)
class Polynomial:
    wavelength: float
    bound: float
    coefficients: np.ndarray
    error_bound: float
    grid_error: float

    @property
    def degree(self):
        return len(self.coefficients)-1


def validate_nugget_power(power):
    if power is not None and (isinstance(power, (bool, np.bool_)) or
                              not isinstance(power, (int, np.integer)) or power < 1):
        raise ValueError("nugget_power must be a positive integer or None")


def nugget_polynomial(power, bound):
    """Exact Chebyshev representation of (lambda / bound)**power."""
    validate_nugget_power(power)
    if power is None:
        raise ValueError("a nugget polynomial requires a power")
    coef = (np.polynomial.Chebyshev([.5, .5]) ** int(power)).coef if bound else np.zeros(1)
    return Polynomial(np.nan, bound, coef, 0., 0.)


def _interpolation_bound(alpha, n):
    # Bernstein ellipse: |e*z*exp(-z)| <= e*alpha*(1+cosh(s))*exp(alpha*(cosh(s)-1)).
    # Balance exponential decay exp(-n*s) against the growth on the ellipse.
    s = min(3., np.arcsinh(n / max(alpha, np.finfo(float).tiny)))
    ch = np.cosh(s)
    logerr = (np.log(4.) + 1 + np.log(alpha) + np.log1p(ch)
              + 2*alpha*np.sinh(s/2)**2 - (n-1)*s - np.log(np.expm1(s)))
    return np.exp(min(logerr, 700.))


def fit_polynomial(wavelength, bound, *, tolerance=1e-9, max_degree=1024):
    t = float(wavelength_time(wavelength))
    if not np.isfinite(bound) or bound < 0 or not 0 < tolerance < 1 or max_degree < 1:
        raise ValueError("invalid bound, tolerance or degree limit")
    if bound == 0:
        return Polynomial(wavelength, 0., np.zeros(1), 0., 0.)
    alpha = t*bound/2
    n = 32
    while _interpolation_bound(alpha, n) > tolerance/8:
        n *= 2
        if n > max(128, 8*(max_degree+1)):
            raise ValueError("degree limit insufficient for this diffusion scale")
    theta = np.pi*(np.arange(n)+.5)/n
    coeff = dct(bandpass(bound*np.cos(theta/2)**2, wavelength), type=2)/n
    coeff[0] *= .5
    interp_error = _interpolation_bound(alpha, n)
    tail = np.r_[np.cumsum(np.abs(coeff[:0:-1]))[::-1], 0.]
    degrees = np.flatnonzero((2*(tail+interp_error) < tolerance*.9) &
                             (np.arange(n) <= max_degree))
    if not len(degrees):
        raise ValueError("degree limit insufficient for requested tolerance")
    k = int(degrees[0])
    p = coeff[:k+1].copy()
    correction = np.polynomial.chebyshev.chebval(-1., p)
    p[0] -= correction
    grid = np.cos(np.linspace(0, np.pi, max(257, 16*n+1)))
    err = np.max(np.abs(np.polynomial.chebyshev.chebval(grid, p)
                        - bandpass((grid+1)*bound/2, wavelength)))
    # Uniform interval bound from interpolation + dropped coefficients + DC correction.
    certificate = float(interp_error + tail[k] + abs(correction)
                        + 16*np.finfo(float).eps*(1+np.log2(n))*np.abs(coeff).sum())
    if max(certificate, err) > tolerance:
        raise ArithmeticError("post-correction approximation exceeds tolerance")
    return Polynomial(wavelength, float(bound), p, certificate, float(err))


def _diameter(points):
    if len(points) < 2:
        return 0.
    try:
        hull = points[ConvexHull(points).vertices]
    except QhullError:
        order = np.argsort(points[:, np.ptp(points, axis=0).argmax()])
        return np.linalg.norm(points[order[0]]-points[order[-1]])
    # Rotating calipers over the convex hull, O(h) antipodal pairs.
    best, j, n = 0., 1, len(hull)
    for i in range(n):
        v = hull[(i+1)%n]-hull[i]
        while True:
            step = hull[(j+1)%n]-hull[j]
            if v[0]*step[1]-v[1]*step[0] <= 0:
                break
            j = (j+1)%n
        best = max(best, np.linalg.norm(hull[i]-hull[j]),
                   np.linalg.norm(hull[(i+1)%n]-hull[j]))
    return best


def scale_eligibility(mesh, wavelength, *, footprint=0., min_cycles=1.):
    """Per-component eligibility: two sampling pitches/footprint diameters and min_cycles periods."""
    wavelength_time(wavelength)
    if not np.isfinite([footprint, min_cycles]).all() or footprint < 0 or min_cycles <= 0:
        raise ValueError("invalid footprint or extent criterion")
    labels = np.unique(mesh.components)
    if wavelength < 2*max(mesh.pitch, footprint):
        return np.zeros(len(labels), bool)
    return np.array([_diameter(mesh.coordinates[mesh.components == c]) >= wavelength*min_cycles
                     for c in labels])
