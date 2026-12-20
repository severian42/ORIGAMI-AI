import numpy as np
import pytest
from origami.intervention import choose
from origami.grok_intervention import measurements,GrokController,forecast

def test_budget_cost_and_abstain():
    values=np.array([[[.5,.6],[1.,.3],[.7,.5],[0.,-1.]]])
    result=choose(values,.1,[1.,2.],budget=2)
    assert result.tolist()==[[-1,0,0,-1]]
    assert choose([.1],[.1],1.)==-1
    assert choose([1.,1.],0.,1.)==0
    with pytest.raises(ValueError):choose(values,0,0)
    with pytest.raises(ValueError):choose(values,np.nan,1)

def test_trace_release_and_sustain():
    x=np.zeros(33)
    ctl=GrokController(dict(mode='memory',threshold=.15,off=150))
    for step,loss,phase in zip(range(0,250,50),[2.,.1,1.,.05,.02],['wait','induce','sustain','release','release']):
        x[3]=loss
        ctl.step(step,x)
        assert ctl.phase==phase
    with pytest.raises(ValueError):ctl.step(350,x)
    schedule=[r['strength'] for r in ctl.trace]
    ctl=GrokController(dict(mode='replay',doses=schedule))
    assert [ctl.step(i*50,x) for i in range(len(schedule))]==schedule

def test_relative_coordinates():
    x=np.random.default_rng(3).normal(size=(4,33))
    v=measurements(x,'orig')
    raw=measurements(x,'raw')
    np.testing.assert_allclose(v[:,15:21]+v[:,21:],raw[:,15:21])
    cfg=dict(mode='active',basis='orig',threshold=.25,ready=.96,tol=.01,hold=.04,off=1600)
    model=dict(weights=np.zeros((54,4)),mean=np.zeros(27),scale=np.ones(27),offset=np.array([.2,.4,.4,.5]))
    ctl=GrokController(cfg,model)
    assert ctl.step(0,np.zeros(33))==0
    assert ctl.step(50,np.zeros(33))==.8
    model['offset'][3]=.1
    for step in range(100,700,50):assert ctl.step(step,np.zeros(33))==.8
    assert ctl.step(700,np.zeros(33))==0
    assert ctl.phase=='release'
