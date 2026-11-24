from itertools import permutations, product
import numpy as np
import pytest
from numpy.testing import assert_allclose
from physwave import (voronoi_mesh, grid_mesh, filter_bank, composition_basis, QuadraticForm,
                      geometry_traces, global_permutation, within_stratum, continuous_reference,
                      boundary_masks, run_boundary_test)
from physwave.moments import Geometry, boundary_form


def native(n):
    pts = [[0,0],[1,.2],[.1,1.5],[1.6,1.8],[6,0],[7,.4],[.8,1.3],[6.4,1.1]][:n]
    hole = [[.40,.5],[.60,.5],[.60,.8],[.40,.8]]
    regions = [((-.5,-.5,2.5,2.5),[hole]),((5.5,-.5,7.5,1.5),[])]
    mesh = voronoi_mesh(pts,regions=regions)
    assert_allclose(mesh.area,12.94,atol=1e-13)
    assert len(np.unique(mesh.components))==2 and np.ptp(mesh.areas)>0
    return mesh


def exhaustive(matrix, arrangements):
    perm = np.array(list(arrangements))
    q = np.einsum("ij,ij->i",perm@matrix,perm)
    return q.mean(),q.var()


@pytest.mark.parametrize("n",[6,7,8])
@pytest.mark.parametrize("channel",["total","composition","adjusted","boundary"])
def test_all_global_permutations_and_exact_geometry(n,channel):
    mesh = native(n)
    y = np.arange(n,dtype=float)**1.5
    frac = np.linspace(.1,.8,n)
    c = np.column_stack((frac/2,frac/2,1-frac))
    p = composition_basis(filter_bank(mesh,[4])[0],c)
    form = (boundary_form(p,np.arange(n)%2==0,np.arange(n)%2==1)
            if channel=="boundary" else QuadraticForm(p,channel))
    matrix = form.apply(np.eye(n))
    assert_allclose(matrix,matrix.T,atol=2e-15)
    assert_allclose(matrix.sum(1),0,atol=1e-14)
    for small in (0,32):
        g = geometry_traces(form,small_n=small,block_size=2)
        assert_allclose([g.T,g.H,g.D],[np.trace(matrix),np.sum(matrix**2),
                                      np.sum(np.diag(matrix)**2)],atol=1e-13,rtol=0)
        assert_allclose(g.diagonal,np.diag(matrix),atol=1e-13,rtol=0)
    ref = global_permutation(y,form,g)
    assert_allclose([ref.mean,ref.variance],exhaustive(matrix,permutations(y)),atol=1e-10,rtol=0)
    assert_allclose(ref.observed,y@matrix@y,atol=1e-12)


@pytest.mark.parametrize("n",[6,7,8])
def test_all_within_stratum_permutations(n):
    mesh = native(n)
    labels = np.array([0]*(n-4)+[1]*3+[2])
    design = np.eye(3)[labels]
    form = QuadraticForm(composition_basis(filter_bank(mesh,[3.7])[0],design))
    y = np.arange(n)**1.8
    matrix = form.apply(np.eye(n))
    blocks = [list(permutations(y[labels==k])) for k in range(3)]
    expected = exhaustive(matrix,(np.concatenate(parts) for parts in product(*blocks)))
    ref = within_stratum(y,form,labels)
    assert_allclose([ref.mean,ref.variance],expected,atol=1e-10,rtol=0)
    assert ref.status=="ok"
    assert_allclose(within_stratum(y+np.eye(3)[labels]@[5,9,-1],form,labels).variance,
                    ref.variance,atol=1e-10)


def test_constant_single_nonzero_and_variance_guard():
    mesh = native(7)
    form = QuadraticForm(composition_basis(filter_bank(mesh,[4])[0],np.ones((7,1))))
    g = geometry_traces(form)
    ref = global_permutation(np.ones(7),form,g)
    assert ref.status=="not_estimable" and np.isnan(ref.z)
    y = np.eye(7)[0]
    ref = global_permutation(y,form,g)
    assert_allclose([ref.mean,ref.variance],[g.diagonal.mean(),g.diagonal.var()],atol=1e-14)
    with pytest.raises(ArithmeticError,match="negative"):
        global_permutation(np.arange(7),form,Geometry(g.T,-1000,g.diagonal))
    with pytest.raises(ValueError,match="annihilate"):
        within_stratum(np.arange(7),form,[0,1,0,1,0,1,0])


def test_saturated_composition_and_numerically_constant_values():
    m = native(7)
    p = composition_basis(filter_bank(m,[4])[0],np.eye(7))
    assert p.saturated
    y = np.arange(7)**1.5
    assert p.energies(y).adjusted==0
    b = boundary_form(p,np.arange(7)<3,np.arange(7)>=3)
    for form in (QuadraticForm(p),b):
        g = geometry_traces(form)
        assert g.H==g.T==g.D==0.
        assert global_permutation(y,form,g).status=="not_estimable"
    total = QuadraticForm(p,"total")
    assert global_permutation(np.full(7,.1),total).status=="not_estimable"


def test_small_n_zero_operator_and_empty_collar():
    for n in (1,2,3):
        mesh = grid_mesh(np.ones((1,n)),1)
        p = composition_basis(filter_bank(mesh,[3])[0],np.ones((n,1)))
        form = QuadraticForm(p)
        y = np.arange(n)**1.5
        ref = global_permutation(y,form)
        assert_allclose([ref.mean,ref.variance],exhaustive(form.apply(np.eye(n)),permutations(y)),atol=1e-14)
        if n<3:
            assert ref.status=="not_estimable"
        collar,interior = boundary_masks(mesh,np.arange(n)==0,0)
        assert not collar.any() and interior.all()
        assert run_boundary_test(y,p,collar,interior).status=="not_estimable"


def test_continuous_modes_and_spherical_formula():
    mesh = native(8)
    z = np.linspace(.2,.8,8)
    c = np.column_stack((z,1-z))
    form = QuadraticForm(composition_basis(filter_bank(mesh,[4])[0],c))
    b = form.apply(np.eye(8))
    y = np.sin(np.arange(8))
    r = y-c@np.linalg.lstsq(c,y,rcond=None)[0]
    ref = continuous_reference(y,form,c)
    assert_allclose([ref.mean,ref.variance],exhaustive(b,permutations(r)),atol=1e-12)
    for mode in ("residual","spherical"):
        a = continuous_reference(y,form,c,mode=mode)
        shifted = continuous_reference(y+c@[2.,3.],form,c,mode=mode)
        assert_allclose([a.observed,a.mean,a.variance],[shifted.observed,shifted.mean,shifted.variance],atol=1e-12)
    from scipy.linalg import null_space
    reduced = null_space(c.T)
    eig = np.linalg.eigvalsh(reduced.T@b@reduced)
    q = len(eig)
    assert_allclose([a.mean,a.variance],
                    [(r@r)*eig.mean(),2*(r@r)**2*eig.var()/(q+2)],atol=1e-13)


def test_stochastic_trace_mode_is_explicit_and_reproducible():
    mesh = native(8)
    f = QuadraticForm(composition_basis(filter_bank(mesh,[3])[0],np.ones((8,1))))
    g = geometry_traces(f,mode="auto",max_colors=1,probes=36)
    exact = geometry_traces(f)
    assert g.approximate and not exact.approximate
    assert_allclose(g.diagonal,exact.diagonal,atol=1e-13)
    assert_allclose(g.H,exact.H,atol=1e-13)
    assert global_permutation(np.arange(8),f,g).approximate
