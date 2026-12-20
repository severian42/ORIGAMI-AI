"""Only target clamped. The two anchors are not clamped or assigned opposite signs."""
import numpy as np
from .latent_graph import quotient,edge_score
def affinities(X,model,steps=5):
    L=quotient(edge_score(X[model['view']],model['edge']),model['rho'])
    # Normalize strengths before propagating, without assuming a known split.
    K=L*.125
    T=np.tanh(K[:,:6,:6])
    messages=np.zeros_like(T)
    for j in range(steps):
        field=K[:,6,:6]+messages.sum(1)
        if j+1==steps:return np.tanh(field)
        q=np.tanh(field[:,:,None]-messages.transpose(0,2,1))
        messages=.5*messages+.5*np.arctanh(np.clip(T*q,-.999999,.999999))
    raise ValueError('Need at least one reading')
def weighted_masks(r,p,batch,scores,first=2,shuffle=False):
    if not 0<=first<6:raise ValueError('unknown scope')
    a=np.zeros((p['n'],p['width']),dtype='f')
    for i,(b,v) in enumerate(zip(batch,scores,strict=True)):
        offset=p['width']-len(b['seq'])
        vals=v[first:6]-v[first:6].mean()
        if shuffle:vals=np.roll(vals,1)
        for j,w in enumerate(vals,first):
            l,h=b['spans'][j];a[i,l+offset:h+offset]=w
    return dict(p,masks=r.mx.array(a[:,None,:]))
