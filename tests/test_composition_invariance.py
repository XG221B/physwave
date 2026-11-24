import numpy as np
import pytest
from numpy.testing import assert_allclose
from physwave import (finite_volume_mesh, filter_bank, composition_basis, QuadraticForm,
                      geometry_traces, grid_mesh)
from physwave.moments import boundary_form


@pytest.mark.parametrize("ell",[1.5,4.,10.])
def test_nonuniform_additivity_invariance_and_exact_transpose(ell):
    rng = np.random.default_rng(48)
    n = 23
    mesh = finite_volume_mesh(rng.normal(size=(n,2)),rng.uniform(.2,4,n),
                              np.column_stack((np.arange(n-1),np.arange(1,n))),
                              rng.uniform(.2,2,n-1),pitch=1.)
    band = filter_bank(mesh,[ell])[0]
    fractions = rng.dirichlet([1,2,3],n)
    c = np.column_stack((fractions[:,:2],fractions[:,2]/2,fractions[:,2]/2))
    p = composition_basis(band,c)
    assert p.rank==2
    f = band.apply(np.eye(n))
    assert not np.allclose(f,f.T)
    assert_allclose(band.transpose(np.eye(n)),f.T,atol=1e-14)
    assert_allclose(p.V,f.T@p.U,atol=1e-14)
    y = rng.normal(size=(n,9))
    e = p.energies(y)
    assert_allclose(e.total,e.composition+e.adjusted,atol=1e-12,rtol=0)
    for _ in range(20):
        shifted = p.energies(y+c@rng.normal(size=(4,9)))
        assert_allclose(shifted.adjusted,e.adjusted,atol=1e-12,rtol=0)
    for channel,value in [("total",e.total),("composition",e.composition),("adjusted",e.adjusted)]:
        form = QuadraticForm(p,channel)
        assert_allclose(form.energy(y),value,atol=1e-13)


def test_rank_zero_component_constant_composition():
    mesh = grid_mesh([[1,1,0,1,1]],1)
    c = np.eye(2)[mesh.components]
    p = composition_basis(filter_bank(mesh,[3])[0],c)
    assert p.rank==0 and p.V.shape==(4,0)
    e = p.energies(np.arange(4))
    assert e.composition==0 and e.total==e.adjusted


def test_periodic_colors_share_probes_but_preserve_signed_low_rank_geometry():
    mesh = grid_mesh(np.ones((3,43)),1)
    x = mesh.coordinates[:,0]
    # Short heat time gives compact finite support and repeated colors.
    p = composition_basis(filter_bank(mesh,[.25],tolerance=1e-5)[0],
                          np.column_stack((x/42,1-x/42)))
    for form in (QuadraticForm(p),boundary_form(p,x<3,x>5)):
        g = geometry_traces(form,small_n=0,block_size=3)
        b = form.apply(np.eye(len(x)))
        assert g.probes < len(x)
        assert_allclose(g.diagonal,np.diag(b),atol=1e-14)
        assert_allclose([g.T,g.H],[np.trace(b),np.sum(b*b)],atol=1e-14)
