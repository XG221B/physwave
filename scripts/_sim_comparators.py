"""Paired latent/count benchmark on a common physical grid. Axes are site, section, gene."""
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

import physwave as pw


PITCH = 10.
WAVES = (40., 90.)
RADII = tuple(w / 4 for w in WAVES)
NGENES = 12
SCENARIOS = ("pure_mean_shift", "pure_composition_shift", "micro_scale_aggregation",
             "macro_to_boundary_redistribution")
PW = "PhysWave"
MORAN = "Patient_MultiRadius_Moran"
PB = "Pseudobulk_MeanDE"
BIO = "PhysWave_D_partial"
EDGE = "Acquisition_edge_D"
TOTAL = "PhysWave_E_tot"
UNADJ = "Unadjusted_Moran"
DEBIAS = "PhysWave_Poisson_debiased"
NAIVE = "Naive_PseudoReplicated"
EB = "PhysWave_EB"


def col_normalize(x):
    x = x - x.mean(axis=0)
    return x / np.sqrt(np.mean(x*x, axis=0))


@lru_cache(1)
def geometry():
    mesh = pw.grid_mesh(np.ones((12, 12), bool), PITCH)
    assert all(pw.scale_eligibility(mesh, w).all() for w in WAVES)
    x, y = mesh.coordinates.T
    # The left anatomical interface and all other crop edges are set before expression.
    left = x == x.min()
    crop = (x == x.max()) | (y == y.min()) | (y == y.max())
    masks = [pw.boundary_masks(mesh, a, PITCH, acquisition=b) for a, b in
             [(left, crop), (crop, left)]]
    weights = [a/a.mean() - b/b.mean() for a, b in masks]
    comp = np.cos(2*np.pi*x/WAVES[1])
    profile = np.exp(-.5*(x/(1.2*PITCH))**2)
    modes = []
    for wavelength, envelope in [(WAVES[0], 1.), (WAVES[1], 1.), (WAVES[0], profile)]:
        phase = 2*np.pi*y/wavelength
        modes.extend([envelope*np.cos(phase), envelope*np.sin(phase)])
    modes = col_normalize(np.column_stack(modes))
    bank = pw.filter_bank(mesh, WAVES)
    neighbors = []
    tree = cKDTree(mesh.coordinates)
    for radius in RADII:
        pairs = tree.query_pairs(radius, output_type="ndarray")
        wi = sparse.csr_matrix((np.ones(len(pairs)), pairs.T), shape=(len(x), len(x)))
        wi = (wi + wi.T).tocsr()
        neighbors.append(wi * (len(x)/wi.sum()))
    return mesh, modes, comp, bank, neighbors, weights


def gene_types(scenario, genes):
    if scenario == "demo":
        return np.resize(np.array(("strict_null", *SCENARIOS)), genes)
    return np.where(np.arange(genes) < genes//3, scenario, "strict_null")


def simulate(rng, arm, scenario, effect):
    mesh, modes, comp, _, _, _ = geometry()
    genes = 15 if scenario == "demo" else NGENES
    kinds = gene_types(scenario, genes)
    patients = 2*arm
    case = (np.arange(patients) >= arm)[:, None]
    # A shared template, independent patient amplitudes and correlated serial innovations.
    amp = np.exp(rng.normal(-.08, .37, (patients, genes, 2)))
    angle = rng.uniform(0, 2*np.pi, (patients, genes, 2))
    serial = rng.normal(size=(patients, 2, genes, 2))
    serial[:, 1] = .8*serial[:, 0] + .6*serial[:, 1]
    scale = amp[:, None] * np.exp(.06*serial) * [.32, .52]
    phase = angle[:, None] + .08*serial
    fine = scale[..., 0] + effect*case[:, None]*(kinds == SCENARIOS[2])
    coarse = scale[..., 1]
    boundary = effect*(kinds == SCENARIOS[3])
    # The redistribution has equal mean and RMS in either arm for the intervention alone.
    def wave_pair(offset, theta):
        coeff = np.stack([np.cos(theta), np.sin(theta)], axis=0)
        basis = modes[:, offset:offset+2]
        rms = np.sqrt(np.einsum("i...,ij,j...->...", coeff, basis.T@basis/len(basis), coeff))
        return coeff/rms
    coarse_pair = wave_pair(2, phase[..., 1])
    remodel_phase = phase[..., 1]
    if scenario in (SCENARIOS[3], "demo"):
        # A new patient phase avoids coherent reinforcement of the background coarse wave.
        remodel_phase = rng.uniform(0, 2*np.pi, (patients, 1, genes)) + .08*serial[..., 1]
    coeffs = np.concatenate([wave_pair(0, phase[..., 0])*fine,
                             coarse_pair*coarse + wave_pair(2, remodel_phase)*(~case[:, None])*boundary,
                             wave_pair(4, remodel_phase)*case[:, None]*boundary])
    field = (modes @ coeffs.reshape(6, -1)).reshape(len(comp), patients*2, genes)
    base = 10 + rng.normal(0, .25, (patients, genes)) + effect*case*(kinds == SCENARIOS[0])
    # Identical underlying mixture in both arms unless composition is the intervention.
    gain = .12 + rng.uniform(-.025, .025, (patients, 1))
    if scenario in (SCENARIOS[1], "demo"):
        gain += case*.16*effect
    mix = .5 + comp[:, None]*gain.repeat(2, axis=0).ravel()
    # A null gene cannot inherit the composition intervention through its loading.
    loading = np.where(kinds == SCENARIOS[1], 5., 0.) if scenario in (
        SCENARIOS[1], "demo") else np.full(genes, 2.)
    rate = base.repeat(2, axis=0)[None] + field + (mix-.5)[:, :, None]*loading
    assert rate.min() > 0 and mix.min() >= 0 and mix.max() <= 1
    return rate, mix, kinds


def filter_sections(bank, values):
    return [v.reshape(values.shape) for v in pw.apply_bank(
        bank, values.reshape(len(values), -1), block_size=64)]


def moran(residual, weights):
    y = residual.reshape(len(residual), -1)
    y = y - y.mean(axis=0)
    denominator = np.einsum("ij,ij->j", y, y)
    product = weights @ y
    return (np.einsum("ij,ij->j", y, product)/denominator).reshape(residual.shape[1:])


def endpoints(y, mix, scenario, *, poisson_exposure=None):
    mesh, _, _, bank, neighbors, weights = geometry()
    field = y - y.mean(0)
    design = mix - mix.mean(0)
    filtered = filter_sections(bank, field)
    fc = pw.apply_bank(bank, design)
    outputs = {PW: [], MORAN: []}
    detail = scenario != "strict_null"
    if detail:
        outputs.update({TOTAL: [], BIO: [], EDGE: [], UNADJ: []})
    if poisson_exposure is not None:
        outputs[DEBIAS] = []
    for i, (v, c, wi) in enumerate(zip(filtered, fc, neighbors)):
        norm = np.einsum("ns,ns->s", c, c)
        beta = np.einsum("ns,nsg->sg", c, v) / norm[:, None]
        r = v - c[:, :, None]*beta
        square = r*r
        adjusted = square.sum(0)
        outputs[PW].append(adjusted)
        # F(y-C beta) equals exactly the PhysWave band residual used above.
        outputs[MORAN].append(moran(field-design[:, :, None]*beta, wi))
        if detail:
            outputs[TOTAL].append(np.einsum("nsg,nsg->sg", v, v))
            outputs[BIO].append(np.einsum("n,nsg->sg", weights[0], square))
            outputs[EDGE].append(np.einsum("n,nsg->sg", weights[1], square))
            outputs[UNADJ].append(moran(field, wi))
        if poisson_exposure is not None:
            u = c / np.sqrt(norm)
            diagonal = total_diagonal(i)[:, None] - bank[i].transpose(u)**2
            outputs[DEBIAS].append(adjusted - np.einsum(
                "ns,nsg->sg", diagonal/poisson_exposure, y))
    out = {key: np.stack(bands, axis=-1) for key, bands in outputs.items()}
    out[PB] = y.mean(0)[..., None]
    return out


@lru_cache(2)
def total_diagonal(i):
    mesh, _, _, bank, _, _ = geometry()
    p = pw.composition_basis(bank[i], np.zeros((len(mesh.areas), 1)))
    return pw.geometry_traces(pw.QuadraticForm(p, "total")).diagonal


@lru_cache(1)
def exact_signs():
    selected = np.asarray(list(combinations(range(10), 5)))
    signs = np.full((len(selected), 10), -1.)
    np.put_along_axis(signs, selected, 1., axis=1)
    return signs


def assignments(n, rng, draws=1999):
    if n == 10:
        return exact_signs(), True
    indices = np.argpartition(rng.random((draws, n)), n//2-1, axis=1)[:, :n//2]
    signs = np.full((draws, n), -1.)
    np.put_along_axis(signs, indices, 1., axis=1)
    return signs, False


def randomize(values, plan):
    """For balanced arms, |t| is a common increasing transform of |signed sum|/||y||."""
    n, genes, bands = values.shape
    flat = values.reshape(n, -1)
    flat = flat-flat.mean(0)
    norm = np.linalg.norm(flat, axis=0)
    z = np.divide(flat, norm, out=np.zeros_like(flat), where=norm > 0)
    delta = z[n//2:].sum(0) - z[:n//2].sum(0)
    signs, exact = plan
    scores = np.abs(signs @ z).reshape(-1, genes, bands).max(axis=2)
    observed = np.abs(delta).reshape(genes, bands).max(1)
    hits = (scores >= observed*(1-1e-12)).sum(0)
    p = (hits+int(not exact))/(len(signs)+int(not exact))
    return p, delta.reshape(genes, bands)


def patients(sections):
    return sections.reshape(len(sections)//2, 2, *sections.shape[1:]).mean(1)
