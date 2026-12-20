"""Local G52 decision heads. Each row is independent. No labels, choices or sibling rows."""
import numpy as np
from .autonomous_graph import unit

def softmax(x):
    y=np.exp(x-x.max(1,keepdims=True))
    return y/y.sum(1,keepdims=True)

def measurements(z,view):
    if view not in ('signed','positive','base'):raise ValueError(view)
    E,H,A,B,r,l,m=(z[k] for k in ('E','H','A','B','r','l','m'))
    sim=(E@H[...,None])[...,0]
    G=E@E.swapaxes(1,2)
    row=np.arange(len(E));role=r.argmax(1)
    t=z['medoid'].argmax(1);u=z['standard'].argmax(1)
    w=softmax(z['standard']/1.35)
    a=softmax(10*sim)
    ez=np.concatenate([E,H[:,None]],1)
    cand=np.stack([H,E[row,t],ez[row,u],unit((ez*w[:,:,None]).sum(1))],1)
    gram=cand@E.swapaxes(1,2)
    f=[role,l[row,role],m[row,role],r[row,role],l.argmax(1)==m.argmax(1),
       w[:,8],w.max(1),w[row,t],(w*w).sum(1),u==8,u==t,
       z['standard'][:,8],z['standard'].max(1),z['medoid'].max(1),
       sim.max(1),sim.mean(1),sim[row,t],sim.std(1),np.sort(sim,1)[:,-2],
       z['length'][:,8],z['length'][row,t],z['length'][row,u]]
    f.extend((cand@H[...,None])[...,0].T)
    f.extend((cand@E[row,t,:,None])[...,0].T)
    extra=[]
    for P in (A,B):
        v=P[row,role];o=P[row,1-role]
        def project(x):return (cand@unit((x[:,:,None]*E).sum(1))[...,None])[...,0]
        V=project(v);O=project(o)
        x=(a*v).sum(1);y=(a*o).sum(1)
        f.extend([x,y,v[row,sim.argmax(1)],o[row,sim.argmax(1)],v[row,t],o[row,t],v.max(1),v.sum(1),o.sum(1),
            np.sort(v,1)[:,-2],(v*w[:,:8]).sum(1),(o*w[:,:8]).sum(1)])
        f.extend(V.T);f.extend(O.T)
        if view=='base':continue
        # Compare two receivers on the same observed memory. Exclude self-edges in corroboration.
        signed=view=='signed'
        c=v/v.sum(1,keepdims=True).clip(1e-8)
        d=o/o.sum(1,keepdims=True).clip(1e-8)
        h=c-d if signed else c+d
        corroboration=((G-np.eye(8))@h[...,None])[...,0]
        rel=project(h)
        delta=V-O if signed else V+O
        unscaled=v-o if signed else v+o
        ev=(a*unscaled).sum(1)
        corroborated=corroboration*unscaled
        extra.extend(rel.T);extra.extend(delta.T)
        extra.extend([ev,(a*corroboration).sum(1),(a*corroborated).sum(1),
            (sim*unscaled).sum(1),corroborated[row,t],rel[:,0]*ev,
            (rel[:,0]-rel[:,1]) if signed else rel[:,0]*rel[:,1],
            (a*h).sum(1)*r.max(1),((h*sim)**2).sum(1),
            ((a*h).sum(1)**2-(a*a*h*h).sum(1))])
    X=np.stack(f+extra,1).astype(np.float64)
    if not np.isfinite(X).all():raise ArithmeticError('invalid gate inputs')
    return X

def predict(params,X):
    x=((X-params['mean'])/params['sd']).clip(-6,6)
    if 'coef' in params:return x@params['coef']+params['bias']
    # Compact numerical decision trees. No pickle or sklearn runtime required.
    ids=np.broadcast_to(params['roots'][:,None],(len(params['roots']),len(x))).copy()
    for _ in range(int(params['depth'])):
        j=params['feature'][ids]
        go=x.astype(np.float32)[np.arange(len(x))[None,:],j.clip(0)]<=params['threshold'][ids]
        ids=np.where(j<0,ids,np.where(go,params['left'][ids],params['right'][ids]))
    return params['values'][ids].mean(0)

def decision(prediction,penalty=0.,restricted=False):
    y=prediction.copy()
    if y.ndim!=2 or y.shape[1]!=4 or not np.isfinite(y).all():raise ValueError('Expected four finite utility scores')
    y[:,1:]-=penalty
    if restricted:y[:,2:]=-np.inf
    return y.argmax(1)
