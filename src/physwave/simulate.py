"""Patient-specific continuous random fields sampled on correlated serial sections."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from anndata import AnnData
from .mesh import grid_mesh, boundary_masks

SCENARIOS = ("strict_null", "pure_mean_shift", "pure_composition_shift",
             "micro_scale_aggregation", "macro_to_boundary_redistribution")


@dataclass(frozen=True)
class Simulation:
    sections: tuple
    scenario: str
    wavelengths: tuple
    affected_genes: tuple
    target_wavelength: float | None


def simulate_cohort(scenario="strict_null", *, patients=8, sections_per_patient=2,
                    shape=(20,20), genes=8, pitch=10., assay="nb", dispersion=30.,
                    exposure=20., correlation=.8, seed=0, effect=1.):
    """Linear mean rate is preserved before count sampling. NB variance is mu+mu²/dispersion.

    The left biological interface is annotated independently of expression. Top,
    bottom and right crop edges are acquisition edges. Continuous Fourier modes
    share patient coefficients, and serial innovations follow a stationary AR(1).
    """
    if (scenario not in SCENARIOS or assay not in ("nb","poisson") or patients < 2 or
        sections_per_patient < 1 or genes < 2 or min(shape)<7 or pitch<=0 or
        exposure<=0 or dispersion<=0 or not 0<=correlation<=1 or not 0<=effect<=2 or
        not np.isfinite([pitch,exposure,dispersion,correlation,effect]).all()):
        raise ValueError("invalid simulation parameters")
    field_seed, assay_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(field_seed)
    count_rng = np.random.default_rng(assay_seed)
    mesh = grid_mesh(np.ones(shape,bool),pitch)
    x, y = mesh.coordinates.T
    row, col = mesh.grid_indices.T
    bio = col == 0
    crop = (row == 0)|(row == shape[0]-1)|(col == shape[1]-1)
    fine, coarse = 4*pitch, min(shape)*pitch*.75
    width = pitch*max(1,round(min(shape)*.12))
    collar, interior = boundary_masks(mesh,bio,width,acquisition=crop)
    names = np.array([f"g{i:03d}" for i in range(genes)])
    targets = np.arange(genes)<max(1, genes//2)
    affected = tuple(names[targets]) if scenario!="strict_null" else ()
    # Predefined gene loadings, shared across all patients and sampled sections.
    loadings = np.where(targets, np.where(np.arange(genes)%2,-1.,1.)*2., 0.)
    out = []
    for patient in range(patients):
        group = int(patient >= patients//2)
        phases = rng.uniform(0,2*np.pi,(2,genes))
        direction = rng.uniform(0,2*np.pi,genes)
        axis = x[:,None]*np.cos(direction)+y[:,None]*np.sin(direction)
        f = 2*np.pi*axis/fine+phases[0]
        c = 2*np.pi*axis/coarse+phases[1]
        patient_base = rng.normal(0,.12,genes)
        patient_coef = rng.normal(0,.14,(2,genes))
        serial = rng.normal(size=(2,genes))
        mix_phase = rng.uniform(0,2*np.pi)
        for j in range(sections_per_patient):
            if j:
                serial = correlation*serial+np.sqrt(1-correlation**2)*rng.normal(size=serial.shape)
            phase_shift = .18*np.tanh(serial)
            fine_field = np.cos(f+phase_shift[0])
            coarse_field = np.cos(c+phase_shift[1])
            mix = np.cos(2*np.pi*x/coarse+mix_phase+.12*np.tanh(serial[0,0]))
            mix_gain = .12 + (.13*effect if group and scenario=="pure_composition_shift" else 0.)
            fractions = .5 + mix_gain*mix
            composition = np.column_stack((fractions,1-fractions))
            coef = patient_coef+.09*serial
            rate = (8+patient_base + (fractions[:,None]-.5)*loadings
                    + fine_field*coef[0]+coarse_field*coef[1])
            if scenario == "pure_mean_shift" and group:
                rate[:,targets] += effect
            elif scenario == "micro_scale_aggregation" and group:
                wave = fine_field[:,targets]
                rate[:,targets] += effect*(wave-wave.mean(0))
            elif scenario == "macro_to_boundary_redistribution":
                bulk = coarse_field[:,targets]
                bulk = bulk-bulk.mean(0)
                localized = np.exp(-.5*(x[:,None]/width)**2)*np.cos(
                    2*np.pi*y[:,None]/fine+phases[0,targets])
                localized -= localized.mean(0)
                localized *= np.sqrt(np.sum(bulk**2,axis=0)/np.sum(localized**2,axis=0))
                rate[:,targets] += effect*(localized if group else bulk)
            if np.min(rate)<=0:
                raise ValueError("simulated negative rate; reduce effect or increase tissue width")
            e = exposure*rng.lognormal(0,.15,len(x))
            mu = e[:,None]*rate
            counts = count_rng.poisson(mu if assay=="poisson" else count_rng.gamma(dispersion,mu/dispersion))
            pid, sid = f"p{patient:03d}", f"p{patient:03d}_s{j:02d}"
            obs = pd.DataFrame(dict(patient_id=pid,section_id=sid,group=group,exposure=e,
                                    tissue_mask=True, biological_boundary=bio, acquisition_edge=crop,
                                    collar=collar,interior=interior),
                               index=[f"{sid}_{k}" for k in range(len(x))])
            var = pd.DataFrame(dict(measured=True, affected=np.isin(names,affected)),index=names)
            ad = AnnData(X=counts,obs=obs,var=var,obsm={"spatial":mesh.coordinates.copy(),
                         "composition":composition},layers={"latent":rate},
                         uns=dict(spatial_unit="um",pitch=float(pitch),scenario=scenario,
                                  grid_shape=list(shape), collar_width=float(width)))
            out.append(ad)
    return Simulation(tuple(out),scenario,(fine,coarse),affected,
                      fine if scenario in SCENARIOS[-2:] else None)
