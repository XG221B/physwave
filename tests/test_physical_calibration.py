import numpy as np
import pytest
from scipy import linalg, sparse
from numpy.testing import assert_allclose
from physwave import (grid_mesh, voronoi_mesh, bandpass, filter_bank, apply_bank, scale_eligibility,
                      boundary_masks, analyze_section, validate_section, simulate_cohort,
                      common_gene_universe, signed_field)
from physwave.scales import fit_polynomial, gershgorin_bound


def test_physical_operator_dense_spectral_oracle_and_bounds():
    mesh = voronoi_mesh([[0,0],[1,.1],[2.2,.2],[.2,1.1],[1.6,1.8]],[-.5,-.5,3,2])
    ev,u = linalg.eigh(mesh.L.toarray())
    bound = gershgorin_bound(mesh.L)
    assert bound>=ev[-1]
    bands = filter_bank(mesh,[.5,2,5,20],tolerance=1e-10)
    rng = np.random.default_rng(7)
    y = rng.normal(size=(5,4))
    for f,actual in zip(bands,apply_bank(bands,sparse.csr_matrix(y),block_size=2)):
        p = f.polynomial
        expected = (u*bandpass(ev,p.wavelength))@u.T@(np.sqrt(mesh.areas[:,None]/mesh.area)*y)
        assert_allclose(actual,expected,atol=1e-10,rtol=0)
        assert_allclose(f.apply(np.ones(5)),0,atol=1e-14)
        assert abs(np.polynomial.chebyshev.chebval(-1,p.coefficients))<1e-14
        lam = np.linspace(0,bound,10001)
        actual_error = np.max(abs(bandpass(lam,p.wavelength)
                               -np.polynomial.chebyshev.chebval(2*lam/bound-1,p.coefficients)))
        assert actual_error<=p.error_bound<=1e-10
    with pytest.raises(ValueError,match="degree limit"):
        fit_polynomial(100,bound,max_degree=2)


@pytest.mark.parametrize("pitch",[1.,2.,4.])
@pytest.mark.parametrize("rotation",[0.,.61])
def test_peak_response_to_physical_neumann_mode(pitch,rotation):
    # Same 128-um tissue, 64-um cosine in stage coordinates for every pitch/rotation.
    n = round(128/pitch)
    mesh = grid_mesh(np.ones((2,n)),pitch,rotation=rotation)
    axis = mesh.coordinates@np.array([np.cos(rotation),np.sin(rotation)])+pitch/2
    ell = 64.
    y = np.cos(2*np.pi*axis/ell)
    # Finite-volume dispersion is known exactly for this cell-centred Neumann mode.
    lam = 4*np.sin(np.pi*pitch/ell)**2/pitch**2
    nominal = 2*np.pi/np.sqrt(lam)
    assert abs(nominal/ell-1)<.007
    waves = np.array([.8*ell,.9*ell,ell,nominal,1.1*ell,1.2*ell])
    bank = filter_bank(mesh,waves,tolerance=1e-9)
    gains = [np.linalg.norm(v)*np.sqrt(len(y))/np.linalg.norm(y) for v in apply_bank(bank,y)]
    assert np.argmax(gains)==3 and gains[3]==pytest.approx(1.,abs=1e-9)
    assert_allclose(gains,bandpass(lam,waves),atol=1e-9,rtol=0)


def test_mask_hole_no_flux_extent_and_acquisition():
    mask = np.ones((5,8),bool)
    mask[2,2] = False
    mask[:,5] = False
    mesh = grid_mesh(mask,2.)
    assert_allclose(mesh.L.toarray(),mesh.S.toarray()/4,atol=1e-15)
    assert np.unique(mesh.components).size==2
    assert_allclose(mesh.S.sum(axis=1),0)
    assert mesh.W.sum()/2 == (mask[:-1]&mask[1:]).sum()+(mask[:,:-1]&mask[:,1:]).sum()
    assert not scale_eligibility(mesh,3).any()
    assert not scale_eligibility(mesh,5,footprint=3).any()
    assert scale_eligibility(mesh,10).tolist()==[True,False]
    x,y = mesh.coordinates.T
    collar, interior = boundary_masks(mesh,x==0,2,acquisition=y==0)
    assert not (collar&interior).any()
    assert not (collar|interior)[y<=2].any()
    assert (x[collar]<=2).all()


def test_clipped_voronoi_shared_face_across_hole_and_collinear_degeneracy():
    ring = [(-1,-1),(3,-1),(3,2),(-1,2)]
    hole = [[.8,.1],[1.2,.1],[1.2,.9],[.8,.9]]
    mesh = voronoi_mesh([[0,0],[2,0]],ring,holes=[hole])
    assert_allclose(mesh.areas,[6-.16,6-.16],atol=1e-13)
    assert_allclose(mesh.W[0,1],(3-.8)/2,atol=1e-14)
    single = voronoi_mesh([[0,0]],ring,holes=[hole])
    assert gershgorin_bound(single.L)==0
    for pts in ([[0,0],[0,0]],[[5,5]]):
        with pytest.raises(ValueError):
            voronoi_mesh(pts,ring)
    with pytest.raises(ValueError,match="tiny"):
        voronoi_mesh([[0,0],[2,0]],ring,min_area=8)


def test_voronoi_sites_on_coverage_outline_are_retained():
    mesh = voronoi_mesh([[0,0],[2,0],[0,2],[2,2]],(0,0,2,2))
    assert_allclose(mesh.areas,1.,atol=1e-14)
    assert_allclose(np.asarray(mesh.W.sum(1)).ravel(),1.,atol=1e-14)


def test_schema_panel_distinction_coordinate_units_and_sparse_block_analysis():
    ad = simulate_cohort(patients=2,sections_per_patient=1,genes=4,shape=(9,9)).sections[0]
    ad.obsm["spatial"] = ad.obsm["spatial"]/1000
    ad.uns.update(spatial_unit="mm",pitch=.01)
    ad.var["measured"] = [True,False,True,True]
    x = np.asarray(ad.X).copy()
    x[:,0] = 0
    ad.X = sparse.csr_matrix(x)
    section = validate_section(ad)
    assert section.unit=="um" and section.coordinates.max()==80
    table = analyze_section(ad,[5,40],block_size=1,debias=True).set_index(["gene","wavelength"])
    assert table.loc[("g000",40),"adjusted"]==0
    assert table.loc[("g000",40),"status"]=="not_estimable"
    assert np.isnan(table.loc[("g001",40),"adjusted"])
    assert table.loc[("g001",40),"status"]=="unmeasured"
    assert table.loc[("g002",5),"status"]=="ineligible"
    universe = common_gene_universe([ad,ad[:,[0,1,2]].copy()])
    assert set(universe)=={"g000","g002"}
    field = signed_field(ad.X,ad.var_names,{"g000":-2,"g001":100,"g002":.2},universe=universe)
    assert_allclose(field,.2*x[:,2])
    ad.obs["exposure"] = -1
    with pytest.raises(ValueError,match="exposure"):
        validate_section(ad)


@pytest.mark.parametrize("bad",["id","unit","mask","composition","coordinates"])
def test_invalid_schema(bad):
    ad = simulate_cohort(patients=2,sections_per_patient=1,genes=2,shape=(7,7)).sections[0]
    if bad=="id":
        ad.obs.loc[ad.obs.index[0],"patient_id"]="other"
    elif bad=="unit":
        ad.uns["spatial_unit"]="pixels"
    elif bad=="mask":
        ad.obs["tissue_mask"]=2
    elif bad=="composition":
        ad.obsm["composition"][0]=[-1,2]
    else:
        ad.obsm["spatial"][0,0]=np.nan
    with pytest.raises(ValueError):
        validate_section(ad)
