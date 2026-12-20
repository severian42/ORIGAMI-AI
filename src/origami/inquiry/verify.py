"""Intervene on document availability while holding each complete answer fixed."""
import numpy as np
from .reader import STEPS,LIMIT,END,pack,render

VIEWS=('AB','BA','A','B','')

def force(r,batch):
    # The prompt's last position predicts the first answer token.
    # Later logits are causal and cannot access the token being scored.
    mx=r.mx
    prompts=[s+y[:-1] for s,y in batch]
    length=max(map(len,prompts))
    h,_,_=r.prefill(prompts,length,cache=False)
    indices=[(i,length-len(y)+j) for i,(_,y) in enumerate(batch) for j in range(len(y))]
    target=mx.array([v for _,y in batch for v in y])
    ix=mx.array(indices)
    z=r.m.model.embed_tokens.as_linear(h[ix[:,0],ix[:,1]]).astype(mx.float32)
    score=mx.take_along_axis(z,target[:,None],axis=1)[:,0]-mx.logsumexp(z,axis=1)
    mx.eval(score)
    score=np.asarray(score)
    segments=np.cumsum([len(y) for _,y in batch])
    return [part.tolist() for part in np.split(score,segments[:-1])],length*len(batch)

def probes(t,case,item):
    cols=pack(t,case,item['pair'])
    strings=[render(t,case,cols,v) for v in VIEWS]
    return [(s,a['tokens']) for a in item['answers'] for s in strings]

def effects(obs):
    """Candidate by view by generated token. Mean log likelihood includes EOS."""
    f,b,a,c,n=[float(np.mean(x)) for x in obs]
    full=(f+b)*.5
    return dict(full=full,forward=f,reverse=b,first=a,second=c,empty=n,
                robust=min(f,b),context=full-n,
                weakest=full-max(a,c),joint=full-a-c+n)
