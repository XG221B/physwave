"""Two-sided randomization inference for within-patient contrasts."""
import numpy as np


def paired_sign_flip_test(differences, *, max_exact_patients=20, draws=19999, seed=0):
    """Test patient-by-gene-by-band differences under joint within-pair sign symmetry.

    The same sign is applied to every feature of a patient. The omnibus statistic
    is the maximum absolute paired t across bands. For larger cohorts use Monte
    Carlo sign draws and the add-one correction. All-zero features have p=1.
    """
    x = np.asarray(differences, dtype=float)
    if x.ndim != 3 or min(x.shape) < 1 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite paired differences (at least two patients, genes, bands)")
    n, genes, bands = x.shape
    if not 0 <= max_exact_patients <= 30 or int(draws) != draws or draws < 1:
        raise ValueError("Invalid enumeration limit or number of draws")
    exact = n <= max_exact_patients
    total = 2 ** (n - 1) if exact else int(draws)
    rng = np.random.default_rng(seed)
    # |t| is strictly increasing in |sum(sign*x)| / ||x|| for fixed n.
    # This also handles zero variance under a particular sign assignment.
    norm = np.linalg.norm(x, axis=0)
    unit = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0).reshape(n, -1)
    observed = np.abs(unit.sum(axis=0)).reshape(genes, bands)
    cutoff = np.maximum(observed - 16 * n * np.finfo(float).eps, 0)
    omni_cutoff = cutoff.max(axis=1)
    hits = np.zeros((genes, bands), dtype=np.int64)
    omni_hits = np.zeros(genes, dtype=np.int64)
    block = max(1, min(1024, 2_000_000 // (genes * bands)))
    bits = np.arange(n - 1, dtype=np.int64) if exact else None
    for start in range(0, total, block):
        size = min(block, total - start)
        if exact:
            # A pattern and its global complement have identical two-sided scores.
            ids = np.arange(start, start + size, dtype=np.int64)[:, None]
            signs = np.ones((size, n))
            signs[:, 1:] -= 2 * ((ids >> bits) & 1)
        else:
            signs = 1.0 - 2 * rng.integers(0, 2, size=(size, n))
        scores = signs @ unit
        np.abs(scores, out=scores)
        scores = scores.reshape(size, genes, bands)
        hits += np.count_nonzero(scores >= cutoff, axis=0)
        omni_hits += np.count_nonzero(scores.max(axis=2) >= omni_cutoff, axis=0)
    mean = x.mean(axis=0)
    se = x.std(axis=0, ddof=1) / np.sqrt(n)
    t = np.divide(mean, se, out=np.zeros_like(mean), where=se > 0)
    fixed = (se == 0) & (mean != 0)
    t[fixed] = np.copysign(np.inf, mean[fixed])
    add = int(not exact)
    return dict(t=t, omnibus=np.abs(t).max(axis=1), p_band=(hits + add)/(total + add),
                p_omnibus=(omni_hits + add)/(total + add), exact=exact, patterns_evaluated=total)
