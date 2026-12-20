"""CPU invariance, intervention and cost checks for G42."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from origami.inquiry.commitment import address, probes, contrast, prefix
from origami.inquiry.commit_policy import evaluate
from origami.inquiry import commit_runtime as runtime


class Words:
    def encode(self,s,add_special_tokens=False):
        return SimpleNamespace(ids=s.split())


def example():
    return json.loads((Path(__file__).parents[1]/'benchmarks/g42/example.json').read_text())


def test_signed_contrast():
    nuisance=np.array([12,17,9,14])
    assert contrast(nuisance)==0
    x=np.array([6,1,2,7])
    assert contrast(x)==5 and contrast(x+nuisance)==5
    assert contrast(x[::-1])==5 and contrast(x[[2,3,0,1]])==-5


def test_text_invariant_assignment():
    c=example()
    p=address(c,[2,7])
    assert p['binding']['pivot']=='Lantern Season'
    assert p['end']==(7,1) and p['rival']==(7,0)
    z=probes(Words(),c,p)
    assert [sum(u!=v for u,v in zip(z[0],a)) for a in z]==[0,2,1,3]
    assert all('Lisbon' in a and 'Prague' in a for a in z)
    c['answer']='Madrid'
    assert address(c,[2,7])==p


def test_reversal_and_preservation():
    f=dict(conf=np.array([1.,2.,3.]),joint=np.array([4.,2.,1.]))
    p=dict(weights=dict(conf=1.,joint=1.))
    assert evaluate(f,p).argmax()==0
    assert evaluate(f,p,'remove').argmax()==2
    assert evaluate(f,p,'reverse').argmax()==2
    assert evaluate(f,p,'roll').argmax()==1
    assert prefix(Words(),'')==[]
    assert prefix(Words(),'Dublin')==['Dublin']


@pytest.mark.parametrize('mode,n,q', [('single',1,0),('single_synthesis',1,0),
                                        ('cheap',3,0),('orig',3,4)])
def test_work_accounting(monkeypatch,mode,n,q):
    monkeypatch.setattr(runtime,'pair',lambda c,w:[2,7])
    monkeypatch.setattr(runtime,'direct',lambda *args:[0])
    monkeypatch.setattr(runtime,'condition',lambda *args:[0])
    monkeypatch.setattr(runtime,'result',lambda r,y,p:dict(text='Lisbon',confidence=-.1,finished=True))
    fake=SimpleNamespace(t=Words(),generate=lambda m:([1]*len(m),[0]*len(m),None))
    monkeypatch.setattr(runtime,'Frozen',lambda m,t:fake)
    calls=[]
    def measurement(reader,prompts,slates):
        calls.append(len(prompts))
        return np.zeros((1,3,4)).tolist()
    monkeypatch.setattr(runtime,'measure',measurement)
    spec=dict(bank='synthesis_plus',family='cpu' if not q else 'signed',weights={'conf':1})
    settings=dict(single='completion',policies={mode:spec})
    out=runtime.CommitmentReader(None,None,[],settings).answer(example(),mode)
    assert out['answer']=='Lisbon'
    assert out['work']['positions']==n*237+q*144
    assert len(out['candidates'])==n
    assert sum(calls)==q
