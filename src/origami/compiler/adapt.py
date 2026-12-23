"""Optional label acquisition and local fitting. None of the acquisition routines needs labels."""
from collections import Counter
from time import perf_counter
import numpy as np
from .core import Compiler,vocabulary
from .graph import DIM,graph,propagate

def _read_pair(pair):
    if len(pair)!=2 or pair[0]['choices']!=pair[1]['choices']:
        raise ValueError('Each pair must have the same choices in the same order')
    return [graph(r['text'],r['choices']) for r in pair]

def _greedy(x,k):
    a=x@x.T
    ids=[]
    for _ in range(k):
        score=np.diag(a).copy();score[ids]=-np.inf
        i=int(score.argmax());ids.append(i)
        a-=np.outer(a[:,i],a[i])/(1+score[i])
    return ids

def suggest(compiler,pairs,*,count=4,method='response',seed=41):
    """Return indices into a list of paired, unlabeled requests. No profile mutation."""
    t=perf_counter()
    if not 1<=count<=len(pairs):raise ValueError('Invalid number of pairs')
    if method not in ('random','uncertainty','features','response'):raise ValueError('Unknown acquisition method')
    rng=np.random.default_rng(seed)
    if method=='random':
        ids=rng.choice(len(pairs),count,replace=False).tolist()
    else:
        gs=[_read_pair(p) for p in pairs]
        if method=='uncertainty':
            masses=[np.mean([propagate(g,compiler.weights)[0].max() for g in pair]) for pair in gs]
            ids=np.argsort(masses)[:count].tolist()
        elif method=='features':
            x=np.zeros((len(gs),DIM))
            for i,pair in enumerate(gs):
                counts=Counter(v for g in pair for _,edges in g['segments'] for _,_,f in edges for v in f)
                for j,v in counts.items():x[i,j]=v
            ids=_greedy(x/np.maximum(1.e-8,np.linalg.norm(x,axis=1,keepdims=True)),count)
        else:
            # Compare probability displacements across a shared local perturbation bank.
            # Coordinate names are arbitrary, so compare the scalar displacement lengths.
            bank=compiler.weights+rng.normal(0,.11,(16,DIM))
            def unit(g,w):
                v=propagate(g,w)[0];return v/max(1.e-9,v.sum())
            x=np.array([[np.linalg.norm(unit(a,w)-unit(b,w)) for w in bank] for a,b in gs])
            ids=_greedy(x-x.mean(1,keepdims=True),count)
    return dict(indices=ids,method=method,seconds=perf_counter()-t)

def adapt(compiler,pairs,*,contrast=1.,steps=16,lr=.035,backend="auto"):
    """Update a copy using only the user's final answers on paired examples."""
    from .learn import batch,forward,choose
    if not pairs or not 1<=steps<=200 or not 0<lr<=1 or not 0<=contrast<=10:raise ValueError('Check adaptation data and settings')
    gs=[g for p in pairs for g in _read_pair(p)]
    labels=[]
    for p in pairs:
        for r in p:
            y=r['answer']
            if isinstance(y,str):y=r['choices'].index(y)
            if type(y)!=int or not 0<=y<len(r['choices']):raise ValueError('Expected a choice or its zero-based index')
            labels.append(y)
    if choose(backend):
        from .apple import adapt as native
        values=native(compiler.weights,gs,labels,steps,lr,contrast)
    else:
        import torch
        w=torch.nn.Parameter(torch.tensor(compiler.weights,dtype=torch.float32))
        opt=torch.optim.AdamW([w],lr=lr,weight_decay=.01)
        x=batch(gs);y=torch.tensor(labels)
        for _ in range(steps):
            pred=forward(w,x)
            err=pred-torch.nn.functional.one_hot(y,pred.shape[1])
            loss=-pred.gather(1,y[:,None]).clamp_min(1.e-15).log().mean()+contrast*(err[1::2]-err[::2]).square().sum(1).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([w],5,error_if_nonfinite=True);opt.step()
        values=w.detach().numpy().astype(float)
    return Compiler(values,compiler.known|set(vocabulary(gs)),threshold=compiler.threshold,article=compiler.article,
                    meta=dict(parent=compiler.meta.get('profile'),adapted_examples=len(gs),steps=steps,contrast=contrast))
