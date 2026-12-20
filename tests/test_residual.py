import numpy as np
import pytest
from origami.inquiry.residual import measure, features, routes, predict
from origami.inquiry.residual_reader import ResidualReader


def test_two_view_gram():
    x=np.random.default_rng(111).normal(size=(15,2,2,4))
    s=features(x,'signed')
    raw=features(x,'raw')
    assert s.shape==raw.shape==(15,80)
    np.testing.assert_allclose(s@s.T,raw@raw.T,atol=1e-4)


def test_independence_and_flips():
    w=np.array([[1.,0.,0.,0.],[1.,0.,0.,0.]])
    x=np.random.default_rng(12).normal(size=(25,2,2,4))
    base=routes(x,w)
    for i in range(2):
        a=x.copy();a[:,i]=x[:,i,::-1]
        np.testing.assert_array_equal(base^(2-i),routes(a,w))
    np.testing.assert_array_equal(base^3,routes(x[:,:,::-1],w))


def test_contrast_only():
    x=np.random.default_rng(9).uniform(size=(5,2,2,4))
    a=np.zeros((8,8));a[4,4]=1.
    p=dict(view='signed',shape='linear',center=np.zeros(80),weight=np.r_[np.zeros(16),a.flatten()])
    z=predict(x,p)
    np.testing.assert_allclose(z,predict(x[:,:,::-1],p))
    x[:,0]=x[:,0,::-1].copy()
    np.testing.assert_allclose(-z,predict(x,p))


def test_schema():
    assert ResidualReader.methods[0]=='direct'
    with pytest.raises(ValueError):
        measure([['q','a']],np.ones((6,8)))
    with pytest.raises(ValueError):
        features(np.empty((2,2,3,4)),'raw')
