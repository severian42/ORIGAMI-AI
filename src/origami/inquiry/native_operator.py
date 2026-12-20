"""Native intervention on the proposed message. No answer options enter this module."""
import numpy as np
from . import distributed_synthesis as ds
from .adaptive_policy import softmax

def initialize(seed=54003):
    import mlx.core as mx
    rng=np.random.default_rng(seed)
    def param(shape,scale):return mx.array(rng.normal(0,scale,shape).astype('f'))
    return dict(a=param((22,24),.17),b=param((24,2),.05),c=param((24,),.03),
                depth=mx.array([1.2,.14,.08]),intercept=mx.array([.25]))

def prepare(engine,ids,length,z):
    import mlx.core as mx
    n=len(ids);top=np.full(n,8)
    prior=(z['raw']-z['raw'].max(1,keepdims=True))/.24
    b=dict(n=n,ids=mx.array(ids),length=mx.array(length),L=mx.array(length[:,8]),top=mx.array(top),score=mx.array(prior.astype('f')))
    aligned,ref,x=ds.kernel(engine.model,b)
    h=softmax(10*z['sim'])
    def ninth(v):return np.column_stack([v,(v*h).sum(1)])
    v,o=ninth(z['v']),ninth(z['o'])
    sim=np.column_stack([z['sim'],np.ones(n)])
    # Both scorers see the membership and competing profile, and the same aligned local support.
    def tile(col):return np.broadcast_to(col[:,None],v.shape)
    group=np.stack([v,o,sim,tile(v[:,-1]),tile(o[:,-1]),tile(z['role']),
                    tile(z['sim'].max(1)),tile(z['score'].max(1))],-1).astype('f')
    a=mx.broadcast_to(mx.array(group)[:,:,None,:],(n,9,14,8))
    base=mx.concatenate([x[...,:8],x[...,9:],a],-1)
    mx.eval(aligned,ref,base)
    return b,aligned,ref,base

def transform(pack,p,view):
    import mlx.core as mx
    if view not in ('signed','standard'):raise ValueError(view)
    b,aligned,ref,x=pack
    direction=1 if view=='standard' else -1
    local=x[...,4]+direction*x[...,8]
    role=x[...,9]+direction*x[...,10]
    proposed=x[...,12]+direction*x[...,13]
    cross=mx.stack([local,role,local*role,role*proposed,proposed*x[...,11]],-1)
    a=mx.concatenate([x,cross],-1)
    out=mx.tanh(a@p['a']+p['c'])@p['b']
    logits=b['score'][:,:,None]+out[...,0]
    w=mx.softmax(logits,axis=1)
    vec=(w[...,None]*aligned).sum(1)
    # Strength is learned per slot. Use a chord, enabling replacement as well as small corrections.
    gate=mx.sigmoid(out[:,8,:,1]+p['intercept'])
    pad=mx.arange(14)[None,:]<b['L'][:,None]
    err=(ds.unit(vec)-ds.unit(ref))*(gate*pad)[...,None]
    return err,w,1.2*mx.tanh(p['depth']),gate
