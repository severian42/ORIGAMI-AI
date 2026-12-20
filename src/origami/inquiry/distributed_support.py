"""Question-dependent witness reliability. Neither options nor gold labels enter features."""
import numpy as np
from .autonomous_graph import unit

def relevance(E,H,A,B,r):
    # E: 8 input embeddings, H: one optional summary, A/B: two posterior families
    n=len(E)
    full=np.concatenate([E,H[:,None]],1)
    sim=full@E.swapaxes(1,2)
    present=(H*H).sum(1)>.5
    available=np.ones((n,9),bool);available[:,-1]=present
    pick=r.argmax(1)
    row=np.arange(n)
    kernel=np.exp(9*(sim[:,-1]-sim[:,-1].max(1,keepdims=True)))
    kernel/=kernel.sum(1,keepdims=True)
    def add(z):return np.concatenate([z,(kernel*z).sum(1,keepdims=True)],1)
    def scalar(v):return np.broadcast_to(v[:,None],(n,9))
    base=[scalar(pick==0),scalar(pick==1),scalar(r.max(1)),scalar(present),
          np.broadcast_to(np.arange(9)==8,(n,9)),sim.mean(-1),np.sort(sim,axis=2)[:,:,-2],
          scalar(sim[:,-1].max(1)),np.einsum('nkd,nd->nk',full,H)]
    rel=[]
    for posterior in (A,B):
        v=posterior[row,pick]
        opp=posterior[row,np.where(pick==0,1,0)]
        # Both families observe the two membership profiles and their positive centroids.
        def match(w):
            return np.einsum('nkd,nd->nk',full,unit((w[:,:,None]*E).sum(1)))
        soft=np.einsum('ni,nij->nj',r,posterior)
        base.extend([add(v),add(opp),add(soft),match(v),match(opp),match(soft),
                     scalar(v.max(1)),scalar(v.sum(1)/8)])
        # Signed membership and how much each candidate explains after removing itself.
        d=v-v.mean(1,keepdims=True)
        lex=match(d)
        gram=sim.copy()
        gram[:,np.arange(8),np.arange(8)]=0.
        other=(gram*d[:,None,:]).sum(2)
        rel.extend([lex,other,lex*add(v-opp),add(v-opp)*other,match(v-opp)])
    a=np.stack(base,-1).astype('f')
    b=np.stack(rel,-1).astype('f')
    # Matched width. The null features are redundant functions of the same data.
    c=np.concatenate([a[:,:,9:14]**2,a[:,:,17:22]**2],-1)
    return {'standard':np.concatenate([a,c],-1),'orig':np.concatenate([a,b],-1)},available

def score(X,M,params):
    z=(X-params['mu'])/params['sd']
    g=np.tanh(z@params['w1']+params['b1'])@params['w2']+params['b2']
    return np.where(M,g[...,0],-1e4)
