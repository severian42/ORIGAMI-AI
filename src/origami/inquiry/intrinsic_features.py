"""Pair affinity families from the first fifteen blocks of frozen LFM3."""
import numpy as np
from .latent_graph import representation,I,J,edge_score,quotient,cavity,exact,summary,diffuse

def measure(raw,center):
    z=representation(raw)
    c=representation(raw,center)
    mass=raw['a'][:,:48,I,J].astype('f').transpose(0,2,1)
    log=np.log1p(100*mass)
    return dict(input=z[:,:,:2],cos=z,attention=log,plain=np.concatenate([z,mass],2),
                standard=np.concatenate([z,log],2),rich=np.concatenate([z,c,log],2))

def evidence(L,m,ctrl='normal'):
    if m['mode']=='direct':return L[:,6,1]-L[:,6,0]
    if m['mode']=='summary':return summary(L)@np.array(m['w'])
    if m['mode']=='exact':return exact(L,m['scale'])
    if m['mode']=='spread':return diffuse(L,m['scale'],m['alpha'])
    if m['mode']=='loop':return cavity(L,m['scale'],m['damp'],m['steps'],ctrl)[:,-1]
    raise ValueError('unknown rule')

def predict(X,m,ctrl='normal'):
    L=quotient(edge_score(X[m['view']],m['edge']),m['rho'])
    return evidence(L,m,ctrl)
