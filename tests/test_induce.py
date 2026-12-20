import numpy as np
import pytest
from origami.inquiry.autonomous import validate
from origami.inquiry.induce_paths import trace,path_scores
from origami.inquiry.induce_focus import focus
from origami.inquiry.induce_readout import features
from origami.inquiry.induce_features import center

def case(s='Example: Tim foo Kim. Result: Tim. Try: Joe foo Ron.'):
    return dict(passage=s,question='Who?',options=['Joe','Ron'])

def test_direction_and_renaming():
    c=case()
    d=case('Example: Abe bar Roy. Result: Abe. Try: Joe bar Ron.')
    assert trace(c,1)==trace(d,1)
    assert trace(c,1)==trace(dict(c,options=c['options'][::-1]),1)[::-1]
    assert trace(c,1)!=trace(case(c['passage'].replace('Result: Tim','Result: Kim')),1)
    assert trace(c,1,'absolute')[0]==trace(c,1,'absolute')[1]
    model=dict(mode='directed',radius=1,weights={list(trace(c,1)[0])[0]:1.})
    assert path_scores(c,model)==[1.,0.]
    assert path_scores(case(c['passage'].replace('Result: Tim','Result: Ed')),model)==[0.,0.]

def test_focus_invariance():
    c=case('At East, Joe called Ron. At West, Ron called Joe.')
    assert focus(c)==(c,-1)
    c['question']='Who called at East?'
    assert focus(c)[0]['passage']=='At East, Joe called Ron.'
    assert focus(dict(c,options=c['options'][::-1]))[0]['passage']==focus(c)[0]['passage']
    assert focus(case())[1]==-1

def test_centering_and_cross():
    rng=np.random.default_rng(44)
    a=center(rng.normal(size=(3,2,4,3)),1)
    b=center(rng.normal(size=(3,4,3)),1)
    x=dict(x=a,r=b,valid=np.ones((3,4),bool),q=rng.normal(size=(3,2)),xV=np.eye(3),rV=np.eye(3),p=None,z=None)
    f=features(x,3)
    np.testing.assert_allclose(f['j'].sum(1),0,atol=1.e-12)
    assert not features(x,3,'delete')['j'].any()
    np.testing.assert_allclose(features(x,3,'swapq')['mq'],-f['mq'])
    np.testing.assert_allclose(features(dict(x,x=a[:,:,::-1],r=b[:,::-1]),3)['j'],f['j'])
    assert not np.allclose(features(x,3,'shuffle')['j'],f['j'])

def test_invalid():
    for opts in [['A','a '],['a'],['<|test|>','A']]:
        with pytest.raises(ValueError):validate(dict(case(),options=opts))

def test_cascade_ties_and_support():
    from origami.inquiry.induce_cascade import cascade
    c=case()
    m={'directed':dict(mode='directed',radius=1,weights={}),
       'absolute':dict(mode='absolute',radius=2,weights={})}
    assert cascade(c,m)[:2]==(None,'abstain')
    m['directed']['weights'][list(trace(c,1)[1])[0]]=1.
    assert cascade(c,m)[:2]==(1,'directed')
    assert cascade(dict(c,options=c['options'][::-1]),m)[:2]==(0,'directed')
