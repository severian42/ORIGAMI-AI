from pathlib import Path
import itertools,json,ast
from types import SimpleNamespace
import numpy as np
from origami.inquiry.directional import ledger,pullback,place_input,track,place_evidence,state_rule
from origami.inquiry.localized import local_features
from origami.inquiry.receiver_math import programs,math_design
from origami.inquiry.receiver_runtime import forest_score,numeric
from origami.inquiry.receiver_code import support
from origami.inquiry.receiver_lfm import generate

examples=json.loads((Path(__file__).parents[1]/'benchmarks/g44/examples.json').read_text())
class Chars:
    def encode(self,s,add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord,s)),offsets=[(i,i+1) for i in range(len(s))])
    def decode(self,x):
        return ''.join(map(chr,x))

def test_swaps_all_short_words():
    names='abcd'
    pairs=list(itertools.combinations(names,2))
    for ops in itertools.product(pairs,repeat=3):
        values=dict(zip(names,names))
        for a,b in ops:values[a],values[b]=values[b],values[a]
        for target in names:assert pullback(names,ops,target)==values[target]
    assert pullback(names,[('a','b'),('b','c')],'c')!=pullback(names,[('b','c'),('a','b')],'c')

def test_swap_no_learned_shortcut():
    s=examples['track']['problem']
    assert len(ledger(s)[1])==2
    v=track(Chars(),s,np.zeros((len(s),64)),[0,12,0])
    assert v['orig']==v['forward']==0 and v['pointer']==1

def test_signed_receiver_and_order():
    c=examples['place']
    now=place_input(c)
    h=np.random.default_rng(44).normal(size=(len(now),64))
    a=local_features(Chars(),c,h,[1.,2.])
    assert a['info']['anchor']=='Lantern'
    for clause in ['moved to Berlin from Dallas','moved from Dallas to Berlin','left Dallas for Berlin']:
        item=dict(c,body=c['body'].replace('moved to Berlin from Dallas',clause))
        assert state_rule(item,'Lantern',1)==1 and state_rule(item,'Lantern',-1)==0
    alt=dict(c,q=c['q'].replace('now hosts','previously hosted'))
    h2=np.pad(h,((0,len(place_input(alt))-len(h)),(0,0)))
    b=local_features(Chars(),alt,h2,[1.,2.])
    np.testing.assert_allclose(a['local'],-b['local'],atol=1e-6)
    np.testing.assert_allclose(a['plain'],b['plain'],atol=1e-6)
    assert not np.allclose(a['wrong'],a['local'])

def test_arithmetic_sensitivities():
    x=np.array([3.,5.,11.])
    p=list(programs(x))
    for j in range(len(x)):
        u=np.eye(3)[j]*1.e-5
        approx=np.array([a[0]-b[0] for a,b in zip(programs(x+u),programs(x-u))])/2e-5
        np.testing.assert_allclose(approx,[m[1][j] for m in p],atol=1e-7)
    assert {z[2] for z in p}==set(range(14))

def test_mention_alignment():
    c=examples['math']
    s=c['body']+' '+c['q']
    x,i,f,v=math_design(Chars(),c,np.zeros((len(s),64)),32)
    assert 32 in x and v['answer'].sum()==1
    assert np.isfinite(v['joint']).all()
    assert numeric('$1,245.12')==1245.12

def test_forest():
    data={'offset':1.,'trees':[[[0,2,1,2,0,0],[0,0,0,0,1,2],[0,0,0,0,1,3]]]}
    assert forest_score(data,[[2.],[3.]]).tolist()==[3.,4.]

def test_support_is_static():
    c={'code':'def f(word, ignore):\n    bad = unknown(ignore)\n    s = word[::-1]\n    return s'}
    names,lines,args=support(c)
    assert names=={'s','word'} and lines=={3,4} and args==['word','ignore']

def test_generation_budget(monkeypatch):
    import origami.inquiry.receiver_lfm as l
    class Cpu:
        def __getattr__(self,k):return getattr(np,k)
        def logsumexp(self,x,axis):return np.logaddexp.reduce(x,axis=axis)
        def eval(self,*args):pass
    calls=[]
    def fake(r,x,valid,states,n,read):
        calls.append((id(states),read,x.shape[1]))
        return np.arange(100)[None,None,:].astype('f'),np.zeros((1,1,3,64))
    monkeypatch.setattr(l,'forward',fake)
    r=SimpleNamespace(mx=Cpu(),m=SimpleNamespace(make_cache=object,config=SimpleNamespace(sliding_window=8192)),t=Chars())
    out,_=generate(r,[dict(seq=[1,2,3],offsets=[(0,1)],start=1)],10)
    assert len(set(x[0] for x in calls))==1
    assert [c[2] for c in calls]==[3]+[1]*9 and sum(c[1] for c in calls)==1
    assert out[0]['positions']==12
