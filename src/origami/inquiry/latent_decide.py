"""Inference from fixed observations. No fitting, labels or sibling examples."""
import numpy as np
from .latent_graph import cavity,edge_score,exact,summary,diffuse,channels,square,I,J,quotient
def delta(L):
    return L[:,-1,1]-L[:,-1,0]

def run_model(spec,X,raw,ctrl='normal',trace=False):
    mode=spec['mode']
    if mode=='native':return np.diff(raw['z'],axis=1)[:,0]
    if mode=='answer':
        a=np.log1p(100*raw['a'].astype(float)[:,:,-1,:2])
        return (a[:,:,1]-a[:,:,0])@np.array(spec['coef'])
    if mode=='cos':return delta(square(X[spec['view']][:,:,spec['index']]))
    L=edge_score(X[spec['view']],spec['edge'])
    if spec.get("rho",0):L=quotient(L,spec["rho"])
    if mode=='direct':s=delta(L)
    elif mode=='loop':
        path=cavity(L,spec['scale'],spec['damp'],spec['steps'],ctrl)
        if trace:return path
        s=path[:,-1]
    elif mode=='exact':s=exact(L,spec['scale'])
    elif mode=='spread':s=diffuse(L,spec['temp'],spec['alpha'])
    elif mode=='summary':s=summary(L)@np.array(spec['coef'])
    else:raise ValueError(mode)
    if 'fusion' in spec:
        s=s*spec['fusion'][0]+np.diff(raw['z'],axis=1)[:,0]*spec['fusion'][1]
    return s
