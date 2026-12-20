"""Estimate a majority from unlabeled witnesses. No suffix data allowed."""
from itertools import combinations
import numpy as np

I,J=np.triu_indices(5,1)
SETS=np.array([[int(i in c) for i in range(5)] for c in combinations(range(5),3)])
SAME=(SETS[:,I]==SETS[:,J]).astype(float)
INCIDENCE=np.eye(5)[I]+np.eye(5)[J]
PROJECT=INCIDENCE@np.linalg.pinv(INCIDENCE)

def cosines(h):
    x=h.astype('f')
    x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
    return (x@x.swapaxes(-1,-2))[...,I,J]

def views(h,center):
    # n, layer, pooling method, group, item, channel
    def pairs(x):
        return cosines(x).transpose(0,3,4,1,2).reshape(len(x),2,10,-1)
    raw=pairs(h)
    out={'raw':raw}
    if center is not None:
        centered=pairs(h.astype('f')-center)
        out.update(center=centered,full=np.concatenate((raw,centered),-1))
    return out

def edges(x,model):
    return x@np.asarray(model['w'])+model['b']

def infer(e,method='joint',rho=0.,scale=1.):
    e=np.asarray(e,float)
    if e.shape[-1]!=10 or not 0<=rho<=1 or scale<=0:raise ValueError('Bad graph')
    if method=='degree':
        strength=(.5+.5*np.tanh(.5*e))@INCIDENCE
        idx=np.argsort(-strength,axis=-1)[...,:3]
        return np.eye(5)[idx].sum(-2)
    L=(e-rho*(e@PROJECT))@SAME.T
    if method=='map':return SETS[L.argmax(-1)]
    if method!='joint':raise ValueError(method)
    z=np.exp((L-L.max(-1,keepdims=True))*scale)
    return (z/z.sum(-1,keepdims=True))@SETS

def predict(X,spec,models):
    x=X[spec['view']]
    e=edges(x,models[spec['view']])
    return infer(e,spec['method'],spec['rho'],spec['scale'])

def signal(p):
    # A flat posterior gives a zero intervention, a selected triple +1 and its complement -1.
    p=np.asarray(p)
    return np.clip((p-.6)/np.where(p>=.6,.4,.6),-1,1)
