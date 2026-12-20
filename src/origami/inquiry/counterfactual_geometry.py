"""G53. A common front end for measuring a prospective token write."""
import numpy as np
from .autonomous_graph import via_edges,cosine,unit
from .adaptive_policy import softmax

def evidence(E,roles,params,config):
    X=E[:,:8];H=E[:,8]
    A=via_edges({'mini':cosine(X)[...,None]},config['graph']['mini'],params)[0]
    A=A.repeat(2,0);X=X.repeat(2,0);H=H.repeat(2,0)
    ix=np.arange(len(X));role=np.array(roles).reshape(-1)
    v=A[ix,role];o=A[ix,1-role]
    G=X@X.swapaxes(1,2)
    score=v*(.5+.5*(G@(v/v.sum(1,keepdims=True).clip(1e-9))[:,:,None])[...,0])
    sim=(X@H[...,None])[...,0]
    assoc=softmax(sim*10)
    h=(assoc*v).sum(1)
    raw=np.column_stack([score,h*.9])
    return dict(E=X,H=H,v=v,o=o,sim=sim,role=role,score=score,raw=raw,idx=score.argmax(1))

def columns(z,p,view):
    """No option text, sibling example or target outcome. One receiver per row."""
    v,o,S,H,X,i=(z[k] for k in ['v','o','sim','H','E','idx'])
    n=len(v);r=np.arange(n);G=X@X.swapaxes(1,2)
    q=softmax(10*S);p0=softmax(z['raw']/.24)
    u=v/v.sum(1,keepdims=True).clip(1e-8)
    t=o/o.sum(1,keepdims=True).clip(1e-8)
    def dot(a,b):return (a*b).sum(-1)
    def weighted(M,w):return unit((M*w[...,None]).sum(1))
    pos=weighted(X,u);neg=weighted(X,t);anchor=X[r,i]
    base=[z['role'],v.max(1),v.sum(1),o.sum(1),v[r,i],o[r,i],dot(q,v),dot(q,o),
          dot(S,u),dot(S,t),S[r,i],S.max(1),S.mean(1),S.std(1),S.min(1),
          dot(H,pos),dot(H,neg),dot(anchor,pos),dot(anchor,neg),dot(pos,neg),
          z['score'].max(1),np.sort(z['score'],axis=1)[:,-2],p0[:,-1],p0[r,i],dot(p0,p0)]
    if view=='evidence':return np.stack(base,1)
    if view not in ('signed','positive','geometry'):raise ValueError(view)
    m=p['means'];h=p['h'];w=p['weight'];L=p['length']
    weights=(w*(np.arange(14)<L[:,None])[:,None,:]).sum(2)/L[:,None]
    f=weighted(m[:,:8],u);g=weighted(m[:,:8],t);summary=m[:,8];source=m[:,8] if p.get('pinned',False) else m[r,i]
    wvec=weighted(m,weights)
    base.extend([L,weights[r,i],weights[:,-1],dot(weights,weights),dot(summary,source),
        dot(wvec,source),dot(summary,wvec),dot(f,g),dot(source,f),dot(source,g)])
    extra=[]
    for j in range(3):
        a=h[:,0,j];b=h[:,1,j];change=b-a
        size=np.linalg.norm(a,axis=1).clip(1e-7)
        base.extend([size,np.linalg.norm(b,axis=1),np.linalg.norm(change,axis=1)/size,dot(unit(a),unit(b))])
        # Both comparator views can see the two states and their displacement.
        for y in [unit(a),unit(b),unit(change)]:
            base.extend(dot(y,d) for d in [source,summary,wvec,f,g])
    if view=='geometry':return np.stack(base,1)
    # Cross the receiver preference with the measured change in the write.
    s=-1 if view=='signed' else 1
    contrast=u+s*t
    dx=unit(f+s*g)
    corroboration=((G-np.eye(8))@contrast[...,None])[...,0]
    c=dot(q,v+s*o)
    strength=(v+s*o)[r,i]
    extra.extend([strength,c,dot(S,contrast),dot(q,corroboration),
                  dot(corroboration,weights[:,:8]),dot(source,dx),dot(wvec,dx),dot(summary,dx)])
    for j in range(3):
        a=h[:,0,j];b=h[:,1,j];delta=unit(b)+s*unit(a)
        direction=unit(delta)
        shifts=(m[:,:8]@direction[...,None])[...,0]
        terms=contrast*shifts
        gain=dot(delta,dx)
        extra.extend([gain,dot(direction,dx),dot(contrast,shifts),dot(terms,corroboration),
                     dot(direction,summary+s*source),gain*strength,gain*c,
                     terms.sum(1)**2-dot(terms,terms)])
    result=np.stack(base+extra,1)
    if not np.isfinite(result).all():raise ValueError('nonfinite geometry')
    return result
