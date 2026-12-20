"""Two separately observed request matches. No outcomes, code words or sibling rows."""
import re
from collections import Counter
import numpy as np

def grams(text,n):
    s=re.sub(r"[^a-z0-9]+"," ",text.lower()).strip()
    return Counter(s.split() if n==0 else [s[j:j+n] for j in range(len(s)-n+1)])

def cosine(u,v):
    return sum(a*v[k] for k,a in u.items())/max(1.,sum(a*a for a in u.values())**.5*sum(a*a for a in v.values())**.5)

def measure(notes,emb):
    """Return two desks by two routes by four similarity measurements."""
    e=np.asarray(emb).reshape(2,3,-1)
    out=[]
    for desk,h in zip(notes,e,strict=True):
        if len(desk)!=3:raise ValueError("Need a query and two examples")
        row=[]
        for j in [1,2]:
            lex=[cosine(grams(desk[0],n),grams(desk[j],n)) for n in [0,2,4]]
            row.append([float(h[0]@h[j]),*lex])
        out.append(row)
    return np.array(out,dtype=np.float32)

def surface(x):
    # A conventional local encoder and its unmodified two-source prompt.
    return (2*x[:,0,:,0].argmax(1)+x[:,1,:,0].argmax(1)).astype(np.int32)

def features(x,view):
    """Identical raw channels. Same 8x8 interaction count in either orthogonal basis."""
    x=np.asarray(x,dtype=np.float32)
    if x.shape[1:]!=(2,2,4):raise ValueError(x.shape)
    if view=='signed':
        z=np.stack([x.sum(2),x[:,:,0]-x[:,:,1]],2)*np.float32(2**-.5)
    elif view=='raw':z=x
    elif view=='main':z=np.zeros_like(x)
    else:raise ValueError(view)
    z=z.reshape(len(x),2,8)
    cross=z[:,0,:,None]*z[:,1,None,:]
    return np.column_stack([x.reshape(len(x),16),cross.reshape(len(x),64)])

def design(x,view,shape):
    # Equal channel budgets. Nonlinearities are applied before either basis.
    z=x.copy().astype(np.float64)
    if shape=='semantic':z[...,1:]=0
    elif shape=='square':z=z*abs(z)
    elif shape=='probability':
        a=8*(z-z.max(2,keepdims=True))
        z=np.exp(a)/np.exp(a).sum(2,keepdims=True)
    elif shape!='linear':raise ValueError(shape)
    return features(z,view).astype(np.float64)

def predict(x,p):
    a=design(x,p['view'],p['shape'])
    return (a-np.asarray(p['center']))@np.asarray(p['weight'])

def rank_score(x,p):
    a=design(x,'signed',p['shape'])[:,-64:].reshape(len(x),8,8)[:,4:,4:]
    v=np.asarray(p['weight'])[-64:].reshape(8,8)[4:,4:]
    u,s,w=np.linalg.svd(v)
    return np.stack([(a*((u[:,:r]*s[:r])@w[:r])).sum((1,2)) for r in range(1,5)])

def signal(z,scale):
    return np.where(z>0,1.,-1.) if scale=='hard' else np.tanh(float(scale)*z)

def axes(p):
    """Two independent projections, extracted once on the training fit."""
    M=np.array(p['weight'][-64:]).reshape(8,8)[4:,4:]
    u,_,vt=np.linalg.svd(M)
    pair=np.stack([u[:,0],vt[0]])
    return pair if pair[0,0]>0 else -pair

def routes(x,basis):
    # Each marginal is local. The two-bit number is only a template table index.
    u=8*(x-x.max(2,keepdims=True))
    h=np.exp(u)/np.exp(u).sum(2,keepdims=True)
    marginal=((h[:,:,0]-h[:,:,1])*basis).sum(2)
    return (2*(marginal[:,0]<0).astype(np.int32)+(marginal[:,1]<0)).astype(np.int32)
