"""Linear and bilinear candidate readouts with shared train-only transforms."""
import numpy as np

def fit_transform(v):
    from scipy.linalg import eigh
    par={}
    for k in ('x','r','p','z','q','lex'):
        a=v[k].reshape(-1,v[k].shape[-1]).astype('d')
        if k=='q':
            par['mean']=a.mean(0)
            a-=par['mean']
        scale=np.maximum(.01 if k!='q' else 1e-5,a.std(0))
        par[k]=scale.astype('f')
        if k not in ('x','r','q'):continue
        m=a/scale
        if k=='q':
            eig,U=eigh(m@m.T,subset_by_index=[len(m)-24,len(m)-1])
            proj=(m.T@U/np.sqrt(eig.clip(1.e-5)))[:,::-1]
        else:
            proj=eigh(m.T@m)[1][:,::-1]
        par[k+'V']=np.ascontiguousarray(proj,dtype='f')
    return {k:v.astype('f') for k,v in par.items()}

def transform(d,par):
    x={k:np.clip((d[k]-(par['mean'] if k=='q' else 0))/par[k],-10,10) for k in ('x','r','p','z','q','lex')}
    x['q']=x['q']@par['qV']
    x['valid']=d['valid']
    return x

def features(x,rank,ctrl='normal'):
    n,c,r,_=x['x'].shape
    valid=x['valid']
    den=valid.sum(1)[:,None,None].astype('f')
    a=x['x']
    b=x['r']
    if ctrl=='shuffle':
        perm=(np.arange(r)[None,:]+1)%valid.sum(1)[:,None]
        b=b[np.arange(n)[:,None],perm]*valid[:,:,None]
    if ctrl=='reverse':b=-b
    if ctrl=='delete':b=b*0
    if ctrl=='swapq':q=-x['q']
    else:q=x['q']
    if rank:
        a=a@x['xV'][:,:rank]
        b=b@x['rV'][:,:rank]
    f={'p':x['p'],'z':x['z'],'m':x['x'].sum(2)/den,
       'j':(a.transpose(0,1,3,2)@b[:,None]).reshape(n,c,-1)/den}
    if rank:
        # Third order for the query-conditioned sentence cross, second for pooled data.
        f['mq']=(a.sum(2)[:,:,:,None]*q[:,None,None,:]).reshape(n,c,-1)/den
        f['jq']=(f['j'][:,:,:min(rank*rank,1024),None]*q[:,None,None,:]).reshape(n,c,-1)
    return f

def make_views(d,par):
    x=transform(d,par)
    x.update({k:par[k] for k in ('xV','rV')})
    return x

def gated(x,w):
    # Conventional soft selection of a sentence before scoring its candidates.
    u,v,b=w['u'],w['v'],w['b']
    h=np.where(x['valid'],x['r']@u,-1e9)
    p=np.exp(h-h.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    return ((x['x']@v)*p[:,None,:]).sum(2)+np.concatenate([x['p'],x['z']],axis=2)@b,p

def predict(d,par,models,key,ctrl='normal'):
    x=make_views(d,par)
    model=models[key]
    if model['method']=='gate':return gated(x,model)[0]
    f=features(x,model['rank'],ctrl)
    return sum(f[k]@w for k,w in model['weights'].items())
