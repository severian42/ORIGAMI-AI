import numpy as np
import pytest
from origami.inquiry.latent_graph import (square,cavity,exact,diffuse,summary,quotient,two_round)
from origami.inquiry.latent_decide import delta

def test_balanced_relay():
    # The target has no direct relation to either anchor.
    L=np.zeros((2,7,7))
    L[:,2,0]=L[:,0,2]=[4,4]
    L[:,2,6]=L[:,6,2]=[3,-3]
    path=cavity(L,steps=5)
    np.testing.assert_array_equal(path[:,0],0)
    np.testing.assert_allclose(path[:,1],exact(L),atol=1.e-10)
    np.testing.assert_allclose(path[:,-1],path[:,1])
    assert path[0,1]<0<path[1,1]
    np.testing.assert_array_equal(cavity(L,control='disconnected'),0)

def test_known_endpoints_and_contrasts():
    rng=np.random.default_rng(46)
    L=square(rng.normal(size=(10,21)))
    u=rng.normal(size=(10,7))
    offsets=(u[:,:,None]+u[:,None,:])*(1-np.eye(7))
    np.testing.assert_allclose(quotient(L+offsets),quotient(L),atol=1.e-10)
    np.testing.assert_allclose(quotient(L).sum(2),0,atol=1.e-10)
    np.testing.assert_allclose(quotient(quotient(L)),quotient(L),atol=1.e-10)
    np.testing.assert_allclose(cavity(L)[:,0],delta(L))
    np.testing.assert_allclose(two_round(L,.7,.5),cavity(L,.7,.5,2)[:,1])

def test_permutations():
    L=square(np.random.default_rng(118).normal(size=(9,21)))
    swap=[1,0,2,3,4,5,6];perm=[0,1,5,3,2,4,6]
    for f in (exact,diffuse,cavity,summary):
        np.testing.assert_allclose(f(L),-f(L[:,swap][:,:,swap]),atol=1.e-9)
        np.testing.assert_allclose(f(L),f(L[:,perm][:,:,perm]),atol=1.e-9)

def test_finite_and_bounds():
    L=square(np.random.default_rng(6).normal(size=(5,21))*1e4)
    assert np.isfinite(cavity(L,steps=8)).all()
    with pytest.raises(ValueError):cavity(L,steps=0)
    with pytest.raises(ValueError):cavity(L,damp=2)

def test_bounded_loop_matches_horizon():
    from origami.inquiry.latent_stop import bounded
    rng=np.random.default_rng(493)
    for scale in (.01,.25,1.,4.):
        L=square(rng.normal(size=(180,21)))
        for damp in (.25,.5,1.):
            paths,bounds,early=bounded(L,scale,damp,8)
            h=cavity(L,scale,damp,8)
            assert np.all(np.abs(h-h[:,:1])<=bounds[:,None]+1.e-9)
            assert np.array_equal([s[-1]>0 for s in paths],h[:,-1]>0)
            assert np.all((h[early]>0)==(h[early,:1]>0))
