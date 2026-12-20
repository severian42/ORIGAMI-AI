"""Small binary factor graph over a seven-span frozen-model episode."""
import itertools
import numpy as np
I,J=np.tril_indices(7,-1)
def square(edge):
    y=np.zeros((len(edge),7,7),dtype=float)
    y[:,I,J]=y[:,J,I]=edge
    return y

def sigmoid(x):
    return .5+.5*np.tanh(x*.5)

def cavity(L,scale=1.,damp=1.,steps=5,control='normal'):
    # Pair potential exp(L_ij s_i s_j / 2), with anchors -1 and +1.
    if steps<1 or not 0<damp<=1:raise ValueError('invalid loop parameters')
    R=np.asarray(L,float)*scale
    g=(R[:,2:,1]-R[:,2:,0])*.5
    K=R[:,2:,2:].copy()*.5
    if control=='rotate':
        K[:,-1,:4]=np.roll(K[:,-1,:4],1,axis=1)
        K[:,:4,-1]=K[:,-1,:4]
    elif control=='disconnected':K[:]=0
    elif control=='absolute':K=np.abs(K)
    elif control not in ('normal','echo'):raise ValueError(control)
    T=np.tanh(K)
    msg=np.zeros_like(K)
    path=[]
    for j in range(steps):
        field=g+msg.sum(1)
        path.append(2*field[:,-1])
        if j+1==steps:break
        src=field[:,:,None]-(0 if control=='echo' else msg.transpose(0,2,1))
        prop=np.arctanh(np.clip(T*np.tanh(src),-1+1.e-9,1-1.e-9))
        msg+=damp*(prop-msg)
    return np.stack(path,axis=1)

def exact(L,scale=1.):
    S=np.array([[-1,1,*r] for r in itertools.product([-1,1],repeat=5)],float)
    logp=L[:,I,J]@(S[:,I]*S[:,J]).T*(scale/2)
    return np.logaddexp.reduce(logp[:,1::2],1)-np.logaddexp.reduce(logp[:,::2],1)

def diffuse(L,temp=1.,alpha=1.):
    # Clamped random walk. Sum to convergence via a small linear solve.
    W=np.exp(np.clip(L*temp,-30,30))*(1-np.eye(7))
    P=W/W.sum(2,keepdims=True)
    b=P[:,2:,1]-P[:,2:,0]
    h=np.linalg.solve(np.eye(5)-alpha*P[:,2:,2:],b[...,None])
    return h[:,-1,0]

def summary(L):
    g=L[:,2:,1]-L[:,2:,0]
    w=L[:,-1,2:6]
    m=g[:,:4];v=np.tanh(m/2);u=np.tanh(w/2)
    return np.stack([g[:,-1],np.tanh(g[:,-1]/2),m.mean(1),v.mean(1),
                     (m*w).mean(1),(u*v).mean(1),((u-u.mean(1,keepdims=True))*v).mean(1),
                     (m*sigmoid(w)).mean(1),v[np.arange(len(v)),w.argmax(1)]],1)

def representation(raw,center=None):
    h=raw['h'].astype('f')
    if center is not None:h-=center
    h=h/np.maximum(np.linalg.norm(h,axis=-1,keepdims=True),1.e-8)
    gram=h@h.swapaxes(-1,-2)
    return gram[:,:,:,I,J].transpose(0,3,1,2).reshape(len(h),len(I),-1)

def channels(raw,center):
    a=raw['a'].astype('f')
    mass=a[:,:,I,J].transpose(0,2,1)
    mass=np.log1p(100*mass)
    z=representation(raw);c=representation(raw,center)
    emb=np.concatenate([z[:,:,:2],c[:,:,:2]],2)
    hidden=np.concatenate([z[:,:,2:],c[:,:,2:]],2)
    return dict(emb=emb,hidden=hidden,attention=mass,combined=np.concatenate([emb,hidden,mass],2))

def edge_score(x,m):
    return square(x@np.asarray(m['w'])+m['b'])

def quotient(L,strength=1.):
    """Project off additive endpoint effects on a complete loop-free graph."""
    n=L.shape[-1]
    if n<3 or L.shape[-2]!=n:raise ValueError('Need a square graph of size >=3')
    row=L.sum(-1)
    g=(row-row.sum(-1,keepdims=True)/(2*(n-1)))/(n-2)
    return L-strength*(g[:,:,None]+g[:,None,:])*(1-np.eye(n))

def two_round(L,scale=1.,damp=1.):
    g=scale*(L[:,2:,1]-L[:,2:,0])
    k=scale*L[:,-1,2:6]
    return g[:,-1]+2*damp*np.arctanh(np.clip(np.tanh(k/2)*np.tanh(g[:,:4]/2),-1+1.e-9,1-1.e-9)).sum(1)
