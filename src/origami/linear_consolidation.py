"""Centered multi-output ridge for internalizing a training-only response."""
import numpy as np

def fit_affine(x,y,penalty):
    """Dual fit. Return one standard affine map with no example dictionary."""
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or not np.isfinite(penalty) or penalty<=0:
        raise ValueError('need aligned matrices and positive regularization')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('nonfinite states')
    u=x.mean(0);v=y.mean(0);z=x-u
    gram=z@z.T
    reg=penalty*max(float(gram.diagonal().mean()),1.e-12)
    coeff=np.linalg.solve(gram+reg*np.eye(len(x)),y-v)
    w=z.T@coeff
    return w,v-u@w

def fit_residual(x,target,groups,grid=(.001,.01,.1,1.,10.)):
    """Select on disjoint groups, returning weights, offset and diagnostics."""
    ids=np.asarray(groups)
    if ids.shape!=(len(x),) or len(np.unique(ids))<4:raise ValueError('need four independent groups')
    _,labels=np.unique(ids,return_inverse=True)
    costs=[]
    for lam in grid:
        total=0.
        for j in range(4):
            held=labels%4==j
            w,b=fit_affine(x[~held],target[~held],lam)
            d=x[held]@w+b-target[held]
            total+=(d*d).sum()
        costs.append(float(total/max(np.square(target.astype(float)).sum(),1.e-12)))
    best=grid[int(np.argmin(costs))]
    w,b=fit_affine(x,target,best)
    return w.astype('f'),b.astype('f'),dict(chosen=best,loss=costs)
