"""Single-stream reference invariants. No model, corpus or MLX required."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from origami.inquiry import reconstruction as rec
from origami.inquiry import reconstruct_runtime as runtime

class Cpu:
    def __getattr__(self,name):
        return getattr(np,name)

    def softmax(self,x,axis):
        p=np.exp(x-x.max(axis=axis,keepdims=True))
        return p/p.sum(axis=axis,keepdims=True)

class Words:
    def encode(self,s,add_special_tokens=False):
        return SimpleNamespace(ids=['NL'] if s=='\n' else s.split())

def example():
    return json.loads((Path(__file__).parents[1]/'benchmarks/g43/example.json').read_text())

def inputs():
    tokens=np.array([[50,51,52,50,51,53]])
    marks=np.zeros((1,6,7),dtype='f')
    marks[0,:,0]=1
    marks[0,:,2]=[1,1,1,2,2,2]
    marks[0,:3,4]=1
    marks[0,3:,5]=1
    ptr=np.broadcast_to(np.log([.3,.1,.1,.1,.2,.2])[None,None,:,None],(1,1,6,rec.HEADS))
    k=np.arange(50,50+rec.K)[None,None,:]
    return (Cpu(),tokens,marks,np.array([[52]]),np.ones((1,1,1)),k,np.zeros_like(k),ptr)

def test_endpoint_map():
    rec0=rec.prepare(Words(),example(),[1.,1.5,1.,0.,1.,0.,0.,0.,2.5,0.,0.])
    assert set(rec0['pair'])=={2,7}
    i=rec0['prompt'].index('Lisbon')
    assert rec0['marks'][i-len(rec0['prompt']),4]==1
    assert not np.any(rec0['marks'][:,4]*rec0['marks'][:,5])

def test_interaction():
    args=inputs()
    out=rec.design(*args,'orig')
    end=rec.GROUPS['pointer']
    assert out.shape==(1,1,rec.K,rec.GROUPS['orig'])
    np.testing.assert_allclose(out[...,:end],rec.design(*args,'pointer'))
    np.testing.assert_allclose(out[...,:15],rec.design(*args,'text'))
    np.testing.assert_allclose(out[0,0,:4,end],np.sign([1,-1,1,-1])*np.log1p([20,10,10,20]),rtol=1.e-5)
    rev=rec.design(*args,'orig','reverse')
    np.testing.assert_allclose(rev[...,:end],out[...,:end])
    np.testing.assert_allclose(rev[...,end:],-out[...,end:])
    assert out[0,0,0,11]==0 # prohibited copy across document boundary

def test_constant_role_cancels_and_offset_invariance():
    args=inputs()
    x=rec.design(*args,'orig')
    a=rec.design(*args[:-1],args[-1]+9.,'orig')
    np.testing.assert_allclose(x,a,atol=1e-5)
    args[2][:,:,4]=1
    args[2][:,:,5]=0
    out=rec.design(*args,'orig')
    assert np.max(abs(out[...,rec.GROUPS['pointer']:]))<1e-5

def test_one_prefill_and_single_cache(monkeypatch):
    class Model:
        n=0
        def make_cache(self):
            self.n+=1
            return object()
    calls=[]
    def forward(r,x,valid,states,n,tap):
        calls.append((x.shape,valid.shape,id(states)))
        return np.arange(100,dtype='f')[None,None,:],np.zeros((1,1,224,64),'f')
    cpu=Cpu()
    cpu.logsumexp=lambda x,axis:np.logaddexp.reduce(x,axis=axis)
    cpu.eval=lambda *xs:None
    monkeypatch.setattr(rec,'forward',forward)
    monkeypatch.setattr(rec,'result',lambda r,y,p:dict(tokens=y.tolist()))
    reader=SimpleNamespace(mx=cpu,m=Model())
    batch=[dict(prompt=[99],pair=[1,2],marks=np.zeros((224,7),'f'))]
    y=rec.generate(reader,batch,dict(group='orig',w=[0.]*rec.GROUPS['orig']))
    assert y[0]['tokens']==[99]*14 and reader.m.n==1
    assert [x[0][1] for x in calls]==[224]+[1]*13
    assert [x[1][1] for x in calls]==list(range(224,238))
    assert len(set(x[2] for x in calls))==1

def test_bad_readout(monkeypatch):
    monkeypatch.setattr(runtime,'Frozen',lambda *a:None)
    with pytest.raises(ValueError):
        runtime.ReconstructionReader(None,None,None,{'text':dict(group='orig',w=[])})

@pytest.mark.parametrize("when,first,later",[
    ("orig",1,1),("remove",0,0),("late",0,1),("early",1,0)])
def test_interaction_switch(monkeypatch,when,first,later):
    from origami.inquiry import reconstruction_timing as timing
    cpu=Cpu()
    cpu.logsumexp=lambda x,axis:np.logaddexp.reduce(x,axis=axis)
    cpu.eval=lambda *xs:None
    model=SimpleNamespace(make_cache=lambda:object())
    reader=SimpleNamespace(mx=cpu,m=model)
    batch=[dict(prompt=[99],pair=[1,2],marks=np.zeros((224,7),'f'))]
    calls=[]
    def advance(reader,x,valid,states,n):
        calls.append((id(states),x.shape[1]))
        return np.arange(100,dtype='f')[None,None,:],None
    def feature(*args):
        group=args[-1]
        f=np.zeros((1,1,rec.K,rec.GROUPS[group]),'f')
        if group=='orig':f[0,0,1,-1]=5
        return f
    monkeypatch.setattr(timing,'forward',advance)
    monkeypatch.setattr(timing,'design',feature)
    monkeypatch.setattr(timing,'result',lambda r,y,p:dict(tokens=y.tolist()))
    out=timing.generate_timed(reader,batch,dict(group='orig',w=[1.]*rec.GROUPS['orig']),when)
    assert out[0]['tokens']==[99-first]+[99-later]*13
    assert len(set(a for a,b in calls))==1 and [b for a,b in calls]==[224]+[1]*13
