"""Native training backends. The shipped reader is NumPy."""
import numpy as np
from .graph import DIM,pack

def batch(graphs):
    import torch
    n,t,*arrays=pack(graphs)
    return (n,t,*(torch.as_tensor(a) for a in arrays))

def forward(w,b):
    import torch
    n,t,fi,offset,where,end,target=b
    count=len(end)
    v=torch.nn.functional.embedding_bag(fi,w[:,None],offset,mode='sum').flatten()
    val=v.clamp(-30,30).exp()
    flat=torch.zeros(count,t,n,n).index_put(tuple(where.T),val,accumulate=True)
    mat=flat+torch.eye(n)
    mat=mat/mat.sum(-1,keepdim=True)
    p=torch.nn.functional.one_hot(end,n).float()[:,None,:]
    for i in range(t):p=p.bmm(mat[:,i])
    return torch.nn.functional.pad(p[:,0],(0,1)).gather(1,target)

def choose(backend):
    from importlib.util import find_spec
    if backend not in ("auto","mlx","torch"):
        raise ValueError("Choose auto, torch or mlx")
    return backend=="mlx" or (backend=="auto" and find_spec("torch") is None and find_spec("mlx") is not None)

def train(graphs,labels,groups,*,epochs=12,seed=0,strength=0.,lr=.055,size=48,shuffled=False,backend="auto"):
    if not 1<=epochs<=200 or not 0<=strength<=10 or lr<=0:raise ValueError('Invalid fit settings')
    if not any(g['segments'] for g in graphs):raise ValueError('No usable links in fitting set')
    if choose(backend):
        from .apple import train as native
        return native(graphs,labels,groups,epochs=epochs,seed=seed,strength=strength,lr=lr,size=size,shuffled=shuffled)
    import torch
    rng=np.random.default_rng(seed)
    w=torch.nn.Parameter(torch.tensor(rng.normal(0,.01,DIM),dtype=torch.float32))
    opt=torch.optim.AdamW([w],lr=lr,weight_decay=.02)
    buckets={}
    for i,group in enumerate(groups):buckets.setdefault(group,[]).append(i)
    blocks=[];ids=[]
    for k in rng.permutation(len(buckets)):
        ids.extend(list(buckets.values())[k])
        if len(ids)>=size:blocks.append(ids);ids=[]
    if ids:blocks.append(ids)
    data=[]
    for ids in blocks:
        b=batch([graphs[i] for i in ids])
        y=torch.tensor([labels[i] for i in ids])
        idx={};pairs=[]
        for j,i in enumerate(ids):
            base=idx.setdefault(groups[i],j)
            if base!=j:pairs.append([base,j])
        pair=torch.tensor(pairs,dtype=torch.long).reshape(-1,2)
        if shuffled and len(pair):pair[:,1]=pair[:,1].roll(1)
        data.append((b,y,pair))
    if strength and not any(len(p) for _,_,p in data):raise ValueError('Relational fitting requires grouped variants')
    history=[]
    for _ in range(epochs):
        losses=[]
        for k in rng.permutation(len(data)):
            b,y,pairs=data[k]
            p=forward(w,b)
            ce=-torch.log(p.gather(1,y[:,None]).clamp_min(1.e-15)).mean()
            # Match signed changes in receiver response on aligned choice coordinates.
            # A preserved outcome has target displacement zero.
            if len(pairs):
                a,c=pairs.T
                residual=p-torch.nn.functional.one_hot(y,p.shape[1]).float()
                contrast=(residual[a]-residual[c]).square().sum(1).mean()
                loss=ce+strength*contrast
            else:loss=ce
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([w],5,error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    return w.detach().numpy().astype(float),history
