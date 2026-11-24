from itertools import combinations, product
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats, special
from physwave import (SCENARIOS, simulate_cohort, validate_section, run_benchmark,
                      grid_mesh, filter_bank, composition_basis, QuadraticForm, poisson_debiased,
                      boundary_masks, run_boundary_test, patient_randomization, aggregate_patients,
                      analyze_cohort, moderated_model, nested_lmm, adjust_pvalues, scale_contrast,
                      analyze_section)
from physwave.moments import geometry_traces


def test_exact_patient_band_and_omnibus_against_independent_t_tests():
    rng = np.random.default_rng(44)
    y = rng.normal(size=(7,3,2))
    groups = np.array([0,0,0,0,1,1,1])
    res = patient_randomization(y,groups)
    obs = stats.ttest_ind(y[groups==1],y[groups==0],equal_var=True).statistic
    stats_perm = []
    for ids in combinations(range(7),3):
        mask = np.isin(np.arange(7),ids)
        stats_perm.append(abs(stats.ttest_ind(y[mask],y[~mask],equal_var=True).statistic))
    stats_perm = np.array(stats_perm)
    assert res["exact"] and res["assignments"]==35
    assert_allclose(res["t"],obs)
    assert_allclose(res["p_band"],np.mean(stats_perm>=abs(obs)-1e-12,axis=0))
    assert_allclose(res["p_omnibus"],np.mean(stats_perm.max(-1)>=abs(obs).max(-1)-1e-12,axis=0))
    mc = patient_randomization(y,groups,exact_limit=0,draws=17,seed=8)
    replay = np.random.default_rng(8)
    hits = np.zeros_like(obs)
    for _ in range(17):
        mask = np.isin(np.arange(7),replay.choice(7,3,False))
        t = stats.ttest_ind(y[mask],y[~mask],equal_var=True).statistic
        hits += np.abs(t)>=abs(obs)-1e-12
    assert not mc["exact"]
    assert_allclose(mc["p_band"],(1+hits)/18)


def test_patients_eligibility_weighting_unit_strata_and_multiplicity():
    rows = []
    for i in range(6):
        for scale in [20,40]:
            for s in [0,1]:
                rows.append(dict(patient_id=i,group=int(i>=3),gene="A",wavelength=scale,unit="um",
                                 section_id=f"{i}-{s}",area=1+2*s,eligible=(i,s)!=(1,0),
                                 adjusted=i+.5*s+.01*scale))
    sections = pd.DataFrame(rows)
    equal = aggregate_patients(sections)
    area = aggregate_patients(sections,weighting="area")
    assert equal.query("patient_id==0 and wavelength==20").adjusted.item()==pytest.approx(.45)
    assert area.query("patient_id==0 and wavelength==20").adjusted.item()==pytest.approx(.575)
    assert equal.query("patient_id==1 and wavelength==20").n_sections.item()==1
    both = pd.concat([sections,sections.assign(unit="spacing")])
    results = analyze_cohort(both)
    assert len(results["patients"])==24
    assert (results["omnibus"].assignments==20).all()
    assert_allclose(adjust_pvalues([.01,.04,np.nan,.03]),[.03,.04,np.nan,.04])
    assert_allclose(adjust_pvalues([.01,.04,np.nan,.03],"holm"),[.03,.06,np.nan,.06])
    assert_allclose(scale_contrast(np.array([[2,4,7],[1,3,5]]),[10,20,40],fine=[10,20],coarse=[40]),[-4,-3])


def test_band_specific_eligibility_and_omnibus_complete_patients():
    rows = [dict(patient_id=i,section_id=str(i),group=i%2,gene="A",wavelength=w,
                 area=1.,adjusted=float((i+1)**2+w*i),eligible=i!=0 or w==10)
            for i in range(8) for w in (10,20)]
    results = analyze_cohort(pd.DataFrame(rows))
    bands = results["bands"].set_index("wavelength")
    assert bands.loc[10,"n_patients"]==8 and bands.loc[10,"assignments"]==70
    assert bands.loc[20,"n_patients"]==7 and bands.loc[20,"assignments"]==35
    assert results["omnibus"].n_patients.item()==7


def test_smyth_moderation_matches_log_variance_moments_and_ols_contrast():
    rng = np.random.default_rng(13)
    n,g = 16,60
    groups = np.repeat([0.,1.],8)
    x = np.column_stack((np.ones(n),groups,rng.normal(size=n)))
    y = x@rng.normal(size=(3,g))+rng.normal(size=(n,g))*np.exp(np.linspace(-1,1,g))
    res = moderated_model(y,x,[0,1,0])
    beta = np.linalg.solve(x.T@x,x.T@y)
    df = n-3
    s2 = ((y-x@beta)**2).sum(0)/df
    d0,s0 = res["prior_df"],res["prior_variance"]
    assert np.isfinite(d0) and d0>0
    assert_allclose(special.polygamma(1,d0/2)+special.polygamma(1,df/2),np.log(s2).var(ddof=1))
    assert_allclose(np.log(s0)+special.digamma(df/2)-np.log(df/2)-special.digamma(d0/2)+np.log(d0/2),
                    np.log(s2).mean())
    post = (df*s2+d0*s0)/(df+d0)
    assert_allclose(res["posterior_variance"],post)
    assert np.ptp(post)<np.ptp(s2)
    t = beta[1]/np.sqrt(post*np.linalg.inv(x.T@x)[1,1])
    assert_allclose(res["t"],t)
    assert_allclose(res["p"],2*stats.t.sf(abs(t),df+d0))
    homog = moderated_model(np.tile(y[:,:1],(1,6)),x,[0,1,0])
    assert np.isinf(homog["prior_df"])


def test_nested_lmm_patient_and_section_intercepts():
    rng = np.random.default_rng(11)
    rows = []
    for i in range(16):
        group = i%2
        patient = rng.normal()
        for j in range(3):
            section = rng.normal(scale=.6)
            for cov in (-1,0,1):
                rows.append((i,j,group,cov,2*group+.5*cov+patient+section+rng.normal(scale=.2)))
    df = pd.DataFrame(rows,columns=["patient_id","section_id","group","cov","value"])
    fit = nested_lmm(df,"value ~ group + cov")
    assert fit.converged and fit.vcomp[0]>0
    assert abs(fit.fe_params["cov"]-.5)<.1


def test_boundary_observed_and_permutation_moments_from_filtered_residuals():
    mesh = grid_mesh([[1,1,1],[1,1,1]],2)
    x,y = mesh.coordinates.T
    c = np.column_stack((x/4,1-x/4))
    p = composition_basis(filter_bank(mesh,[6])[0],c)
    collar,inside = boundary_masks(mesh,x==0,.5,acquisition=(x==4)&(y==2))
    field = np.array([.1,1.,-4,3,2,-1])
    result = run_boundary_test(field,p,collar,inside)
    from itertools import permutations
    perm = np.array(list(permutations(field))).T
    u = p.residual(p.band.apply(perm))
    values = (mesh.area/mesh.areas[collar].sum()*(u[collar]**2).sum(0)
              -mesh.area/mesh.areas[inside].sum()*(u[inside]**2).sum(0))
    assert_allclose([result.observed,result.mean,result.variance],[values[0],values.mean(),values.var()],atol=1e-12)


def test_poisson_debiased_expectation_by_product_pmf():
    mesh = grid_mesh([[1,1,1]],1)
    p = composition_basis(filter_bank(mesh,[3])[0],np.ones((3,1)))
    form = QuadraticForm(p)
    g = geometry_traces(form)
    e = np.array([.5,.8,1.4])
    rate = np.array([.9,1.4,.5])
    vals = np.array(list(product(range(19),repeat=3)))
    weights = stats.poisson.pmf(vals,e*rate).prod(1)
    assert_allclose(weights.sum(),1.,atol=1e-14)
    b = form.apply(np.eye(3))
    z = vals/e
    raw = np.einsum("ij,ij->i",z@b,z)
    corrected = raw-(vals/e**2)@np.diag(b)
    for j in (0,19,399,1253):
        assert_allclose(poisson_debiased(vals[j],e,form,g),corrected[j],atol=1e-14)
    assert_allclose(weights@corrected,rate@b@rate,atol=1e-13)
    assert weights@raw>rate@b@rate


@pytest.mark.parametrize("scenario",SCENARIOS)
def test_simulator_scenarios_and_hierarchy(scenario):
    kw = dict(patients=4,sections_per_patient=2,shape=(9,10),genes=4,seed=19,assay="poisson")
    sim = simulate_cohort(scenario,**kw)
    null = simulate_cohort("strict_null",**kw)
    assert len(sim.sections)==8
    assert len({validate_section(ad).patient_id for ad in sim.sections})==4
    for ad,base in zip(sim.sections,null.sections):
        assert validate_section(ad).composition.shape==(90,2)
        delta = ad.layers["latent"]-base.layers["latent"]
        assert np.all(ad.X>=0) and np.all(ad.X==np.floor(ad.X))
        assert_allclose(delta[:,2:],0)
        if ad.obs.group.iloc[0]==0 and scenario!="macro_to_boundary_redistribution":
            assert_allclose(delta,0)
        if ad.obs.group.iloc[0] and scenario!="strict_null":
            if scenario=="pure_mean_shift":
                assert_allclose(delta[:,:2],1.)
            elif scenario=="pure_composition_shift":
                change = ad.obsm["composition"][:,0]-base.obsm["composition"][:,0]
                assert_allclose(delta[:,:2],change[:,None]*[2,-2],atol=1e-14)
            else:
                assert np.ptp(delta[:,0])>1 and abs(delta[:,0].mean())<1e-13
    serial = simulate_cohort(scenario,**dict(kw,correlation=1))
    assert_allclose(serial.sections[0].layers["latent"],serial.sections[1].layers["latent"])
    assert not np.array_equal(serial.sections[0].X,serial.sections[1].X)


def test_end_to_end_latent_count_benchmark_summaries():
    result = run_benchmark("micro_scale_aggregation",patients=4,sections_per_patient=1,
                           shape=(8,9),genes=4,seed=4)
    assert result["peak_ram_bytes"]>0 and result["wall_seconds"]>0
    summary = result["summary"]
    assert set(summary["mode"])=={"latent","counts"}
    assert (summary.n_tested==4).all() and (summary.n_null==2).all()
    for col in ["auroc","auprc","bh_fdr","power","scale_localization_accuracy"]:
        assert summary[col].between(0,1).all()
    for row in summary.itertuples():
        assert row.fpr_ci[0]<=row.fpr<=row.fpr_ci[1]


def test_high_level_within_stratum_and_mixed_component_eligibility():
    ad = simulate_cohort(patients=2,sections_per_patient=1,shape=(9,9),genes=2).sections[0]
    ad.obs["cell_type"] = np.where(ad.obs_names.str.endswith("0"),"A","B")
    del ad.obsm["composition"]
    xy = ad.obsm["spatial"]
    ad.obs["tissue_mask"] = (xy[:,0]<40)|((xy[:,0]==80)&(xy[:,1]==80))
    ad = ad[np.random.default_rng(13).permutation(ad.n_obs)].copy()
    res = analyze_section(ad,[40],layer="latent")
    assert (res.reference=="within").all()
    assert (res.area==3600).all()
    assert np.isfinite(res.z).all()
