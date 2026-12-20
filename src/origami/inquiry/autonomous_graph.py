"""Exact marginalization over unlabeled partitions of eight messages."""
import numpy as np
from functools import lru_cache
I,J=np.triu_indices(8,1)
E=np.eye(8)[I]+np.eye(8)[J]
P=E@np.linalg.pinv(E)-np.ones((28,28))/28

def partitions(v=(0,)):
    if len(v)==8:
        yield v
    else:
        for i in range(max(v)+2):
            yield from partitions(v+(i,))

@lru_cache(1)
def atlas():
    s=np.asarray(list(partitions()))
    same=s[:,:,None]==s[:,None,:]
    count=same.sum(-1)
    # Equal marginal mass across tied groups, not across all messages.
    masks=[]
    for best in [count.max(1),count.min(1)]:
        m=(count==best[:,None]).astype(float)
        masks.append(m/(m.sum(1)/best)[:,None])
    masks.append(same[:,-1].astype(float))
    return same[:,I,J].astype(float),np.stack(masks,1).reshape(len(s),24),s.max(1)+1

def unit(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))

def cosine(x):
    v=unit(x.astype('f'))
    return (v@v.swapaxes(-1,-2))[...,I,J]

def features(h,center):
    def f(a):return cosine(a).reshape(len(a),-1,28).transpose(0,2,1)
    raw=f(h);c=f(h.astype('f')-center)
    return dict(raw=raw,center=c,full=np.concatenate([raw,c],-1))

def closure(e):
    # Other messages vote on an edge. Endpoints cannot vote for themselves.
    x=np.zeros((len(e),8,8))
    x[:,I,J]=x[:,J,I]=np.tanh(e/2)
    return (x@x)[:,I,J]/6

def graph(e,spec):
    H,A,K=atlas()
    e=np.array(e,float)
    L=e-spec['rho']*(e@P)+spec['tri']*closure(e)+spec['offset']
    scores=L@H.T
    if spec['temp']==0:
        w=(scores==scores.max(1,keepdims=True)).astype(float)
    else:w=np.exp((scores-scores.max(1,keepdims=True))/spec['temp'])
    w/=w.sum(1,keepdims=True)
    return (w@A).reshape(-1,3,8),w@np.eye(9)[K],w@H

def via_edges(X,cfg,params):
    v=cfg['view']
    e=X[v]@params[v+'_w']+params[v+'_b']
    return graph(e,cfg)

def project(x,mu):
    return unit(x.astype('f')-mu)

def route(x,params,spec):
    # x = batch, layer, pool, channel
    if spec['kind']=='mini':z=project(x,params['route_mu'])
    else:
        v=project(x,params['route_mu'])
        z=unit(v[:,spec['start']:spec['stop'],spec['pool']:spec['end']].reshape(len(x),-1))
    logits=z@params['route_w']+params['route_b']
    w=np.exp(logits-logits.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)

def select(profiles,r,rule='hard'):
    if rule=='hard':weights=np.eye(3)[r.argmax(-1)]
    elif rule=='soft':weights=r
    else:raise ValueError(rule)
    return np.einsum('nr,nri->ni',weights,profiles)

def contrast(v):
    c=v.mean(-1,keepdims=True)
    return np.clip((v-c)/np.maximum(.08,np.where(v>c,1-c,c)),-1,1)
