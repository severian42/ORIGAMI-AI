"""Shared frozen G52 action interface. All branches settle on one answer state."""
import numpy as np
from . import answer_synthesis as s,distributed_synthesis as ds
from .distributed_reader import priority

ACTIONS=('preserve','replace','reconstruct','reconstruct_pinned')

def routes(tools,q,emb):
    a=s.routing(q,tools)
    p={k[5:]:v for k,v in tools['params'].items() if k.startswith('mini_route')}
    b=s.route(emb,p,tools['settings']['role']['mini'])
    # Both roles are possible. Latest is outside the current task.
    r=np.sqrt(np.clip(a*b,1e-16,None))
    r[:,2]=0
    return a,b,r/r.sum(1,keepdims=True)

def priorities(rank,E,H,A,B,r):
    return {name:priority(rank,E,H,A,B,r,name) for name in ('medoid','standard')}

def commit(model,t,tokens,lens,Z,learn,action,writer='standard'):
    import mlx.core as mx
    action=np.asarray(action)
    if action.shape!=(len(tokens),) or not np.isin(action,np.arange(4)).all():
        raise ValueError('One known action per request is required')
    if not (lens[:,8]>0).all():raise ValueError('Need a proposal')
    anchor=np.where(action==1,Z['medoid'].argmax(1),np.where(action==2,Z['standard'].argmax(1),8))
    b=ds.prepare(model,t,tokens,lens,Z['standard'],1.35,anchor)
    params={k.split('_')[-1]:mx.array(v) for k,v in learn.items() if k.startswith(writer+'_')}
    e,w,g=ds.mix(b,ds.kernel(model,b),params,writer)
    e=mx.where(mx.array(action>=2)[:,None,None],e,0)
    state,h,delta=ds.process(model,b,(e,w,g),gain=1.5)
    if np.any(delta[action<2]!=0):raise ArithmeticError('Unedited anchor changed')
    return state,dict(index=anchor,length=np.asarray(b['L']).copy(),hidden=h,delta=delta)
