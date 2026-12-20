import numpy as np
import pytest
from origami.frozen import facts,render,resolve,chain_views,news_views,components,intervene
from origami.frozen_address import address
from origami.frozen_memory import select_rows,source_rank
from origami.frozen_reader import focus

EX=' Amy likes red. Max copies Tim. Joe likes gray. Tim likes black. Sue likes blue. Eve likes pink. Leo likes red. Amy copies Max. Jon likes gold. Amy likes'

def test_invariance():
    x=np.random.default_rng(12).normal(size=(11,4,6))
    a,b,c,d=x.transpose(1,0,2)
    q,e,m=components(x)
    np.testing.assert_allclose(q+e+m+x.mean(1),a)
    np.testing.assert_allclose(intervene(x,'joint',-2.,np),(a+c+b-d)/2)
    np.testing.assert_allclose(intervene(x,'joint',0.,np),a)
    np.testing.assert_allclose(intervene(x,'joint',1.,np)-a,m)
    np.testing.assert_allclose(np.linalg.norm(intervene(x,'bounded',100.,np),axis=1),np.linalg.norm(a,axis=1))
    pure=np.stack([a+c,b+c,a+d,b+d],axis=1)
    np.testing.assert_allclose(components(pure)[2],0,atol=1e-12)
    assert np.isfinite(intervene(np.zeros_like(pure),'bounded',2.,np)).all()

def test_counterfactuals():
    cross,lut=chain_views(EX)
    assert cross.cross()[0]==EX
    assert resolve(*facts(cross.cross()[2]))==lut['black']
    assert set(lut)==set(lut.values()) and all(x!=y for x,y in lut.items())
    v=news_views(' A b',' A book',' book')
    assert v.cross()[3]==' Article:\nHeadline: book'
    assert v.cross()[2]==' Article:\nHeadline: A book'

def test_recovery():
    rows,q=facts(EX)
    assert render(rows,q)==EX and resolve(rows,q)=='black'
    assert address(rows,q)==(('Tim','likes'),3)
    assert select_rows(rows,q,'graph')==select_rows(rows,q,'relation')
    assert focus(EX,'single')==(' Tim likes black. Tim likes',[3])
    assert focus(EX,'root')[0].endswith('. Tim likes')
    assert resolve(*facts(focus(EX)[0]))=='black'

def test_cycle():
    for s in (address,resolve):
        with pytest.raises(ValueError):
            s(*facts(' A copies B. B copies A. A likes'))

def test_same_coverage_many_orders():
    g=np.random.default_rng(130)
    rows,q=facts(EX)
    for _ in range(100):
        g.shuffle(rows)
        p=select_rows(rows,q,'relation')
        assert p==select_rows(rows,q,'graph')
        assert resolve([rows[i] for i in p],q)==resolve(rows,q)

def test_source():
    a,b,c=source_rank(['Black and red','Blue and red','red hat'],'red Black')
    assert a[1]>b[1]==c[1]==0
    assert a[0]>b[0] and a[2]==2

def test_query_not_answer():
    rows,q=facts(EX)
    node,i=address(rows,q)
    rows[i]=(*rows[i][:2],'unknown')
    assert address(rows,q)==(node,i)
