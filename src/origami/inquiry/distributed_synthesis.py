"""Token field for G51. All options are downstream of the latent note."""
import numpy as np
from .answer_synthesis import NOTE,_ids
from .semantic_memory import _check

def tokenize(t,texts):
    a=np.zeros((len(texts),9,14),np.int32)
    lens=np.zeros(a.shape[:2],np.int32)
    cache={}
    for j,row in enumerate(texts):
        if len(row)!=9:raise ValueError('Expected 8 witnesses plus an optional hint')
        for i,s in enumerate(row):
            if s is None and i==8:continue
            if s not in cache:cache[s]=_ids(t,' '+_check(s))
            z=cache[s]
            if not 1<=len(z)<=14:raise ValueError('Evidence must have 1 to 14 tokens')
            a[j,i,:len(z)]=z;lens[j,i]=len(z)
    return a,lens

def prepare(model,t,tokens,lens,score,temperature=1.,forced=None):
    import mlx.core as mx
    n=len(score)
    valid=lens>0
    score=np.where(valid,score,-1e4)
    idx=score.argmax(1) if forced is None else np.array(forced)
    length=lens[np.arange(n),idx]
    assert (length>0).all()
    top=mx.array(idx);L=mx.array(length)
    allids=mx.array(tokens)
    base=allids[mx.arange(n),top]
    # Exact G50 text path when the learned write is disabled.
    lead=_ids(t,NOTE);end=_ids(t,'\n');assert len(lead)==12 and len(end)==1
    seq=mx.concatenate([mx.array([lead]*n),base,mx.zeros((n,1),dtype=base.dtype)],1)
    seq=mx.where(mx.arange(27)[None,:]==(L+12)[:,None],end[0],seq)
    keep=mx.arange(27)[None,:]<(L+13)[:,None]
    span=(mx.arange(27)[None,:]>=12)&(mx.arange(27)[None,:]<(L+12)[:,None])
    x=model.model.embed_tokens(seq)
    z=(score-score.max(1,keepdims=True))/temperature
    return dict(x=x,ids=allids,n=n,idx=idx,top=top,L=L,length=mx.array(lens),
                score=mx.array(z.astype('f')),span=span,valid=keep)

def unit(x):
    import mlx.core as mx
    return x/mx.sqrt(mx.sum(x*x,-1,keepdims=True)+1e-10)

def kernel(model,b):
    """Return a target length by 9 by d set of independently aligned token vectors."""
    import mlx.core as mx
    E=model.model.embed_tokens(b['ids']).astype(mx.float32)
    n=b['n']
    ref=E[mx.arange(n),b['top']]
    pos=mx.arange(14,dtype=mx.float32)+.5
    s=pos[None,:]/b['L'][:,None]
    v=pos[None,None,:]/mx.maximum(b['length'][:,:,None],1)
    sim=unit(ref)[:,None]@unit(E).swapaxes(-1,-2)
    gap=mx.abs(s[:,None,:,None]-v[:,:,None,:])
    live=pos[None,None,:]<b['length'][:,:,None]
    # Normalize alignment within each message before mixing across messages.
    logits=mx.where(live[:,:,None,:],5*sim-6*gap,-1.e8)
    align=mx.softmax(logits,axis=-1)
    aligned=align@E
    anchor=(mx.arange(9)[None,:]==b['top'][:,None])[:,:,None,None]
    aligned=mx.where(anchor,ref[:,None],aligned)
    peak=(align*sim).sum(-1)
    agreement=unit(aligned)@unit(ref)[:,None].swapaxes(-1,-2)
    agreement=mx.sum(agreement*mx.eye(14)[None,None],-1)
    length=b['length'][:,:,None]/14
    raw=b['score'][:,:,None]
    probs=mx.softmax(raw,axis=1)
    context=unit((probs[:,:,:,None]*aligned).sum(1,keepdims=True))
    support=mx.sum(unit(aligned)*context,-1)
    neg=unit((mx.where(b['length'][:,:,None,None]>0,1-probs[:,:,:,None],0)*aligned).sum(1,keepdims=True))
    other=mx.sum(unit(aligned)*neg,-1)
    ones=mx.ones_like(peak)
    fields=[ones,anchor[...,0]*ones,peak,agreement,support,length*ones,
            mx.clip(raw,-5.,0.)*ones,s[:,None,:]*ones,(support-peak),other]
    return aligned,ref,mx.stack(fields,-1)

def mix(b,basis,params,method):
    import mlx.core as mx
    aligned,ref,x=basis
    if method=='orig':
        # Replace two redundant positive features by within-slot signed contrasts.
        v=x[...,4]-x[...,9]
        x=mx.concatenate([x[...,:8],v[...,None],(v*x[...,6])[...,None]],-1)
    elif method=='standard':
        x=mx.concatenate([x[...,:8],(x[...,4]**2)[...,None],(x[...,4]*x[...,6])[...,None]],-1)
    else:raise ValueError(method)
    z=mx.tanh(x@params['a'])@params['b']
    logits=b['score'][:,:,None]+1.6*z[...,0]
    w=mx.softmax(logits,axis=1)
    vec=(w[...,None]*aligned).sum(1)
    pad=mx.arange(14)[None,:]<b['L'][:,None]
    # Project out the representative itself to avoid amplifying its norm.
    err=unit(vec)-unit(ref)
    err=err-(err*unit(ref)).sum(-1,keepdims=True)*unit(ref)
    g=mx.tanh(params['depth'])
    return err*pad[:,:,None],w,g

def process(model,b,signal=None,stop=24,control='normal',gain=1.):
    import mlx.core as mx
    x=b['x'];live=b['valid'];n=b['n']
    if stop==25:
        x=b["train_x"];live=b["train_valid"]
    mask=mx.arange(x.shape[1])[:,None]>=mx.arange(x.shape[1])[None,:]
    caches=model.make_cache() if stop==24 else [None]*stop
    state=[];snapshots=[];displacement=[]
    for i,(layer,c) in enumerate(zip(model.layers,caches)):
        if signal is not None and i in (0,3,7):
            err,w,depth=signal
            if control=='flat':
                err=mx.broadcast_to(err.sum(1,keepdims=True)/b['L'][:,None,None],err.shape)
            elif control=='rotate':
                ids=(mx.arange(14)[None,:]+1)%b['L'][:,None]
                err=mx.take_along_axis(err,ids[:,:,None],axis=1)
            elif control=='reverse':err=-err
            elif control!='normal':raise ValueError(control)
            old=x[:,12:26].astype(mx.float32)
            norm=mx.sqrt(mx.sum(old*old,-1,keepdims=True)+1e-10)
            step=depth[(0,3,7).index(i)]*gain
            y=unit(old/norm+step*err)*norm
            y=mx.where(b['span'][:,12:26,None],y.astype(x.dtype),x[:,12:26])
            if stop==24:displacement.append(((y.astype(mx.float32)-old)**2).sum((1,2)))
            x=mx.concatenate([x[:,:12],y,x[:,26:]],1)
        if layer.is_attention_layer:
            x=layer(x,mask[None,None],c)
            if c is not None:state.append((c.keys[:,:,:27],c.values[:,:,:27]))
        else:
            if c is not None:c.lengths=b['L']+13
            x=layer(x,live,c)
            if c is not None:state.append((c[0],))
        if stop!=25 and i in (6,10,18):
            snapshots.append((x.astype(mx.float32)*b['span'][:,:,None]).sum(1)/b['L'][:,None])
    if stop==25:
        h=model.model.embedding_norm(x[mx.arange(n),b['end']])
        return model.model.embed_tokens.as_linear(h)[:,b['codes']].astype(mx.float32)
    if stop!=24:return mx.stack(snapshots,1)
    hidden=snapshots[-1];delta=mx.stack(displacement,1) if displacement else mx.zeros((n,3))
    mx.eval(x,hidden,delta,*[v for kv in state for v in kv])
    h=np.asarray(hidden).copy()
    if not np.isfinite(h).all():raise ArithmeticError('Invalid hidden state')
    return dict(kv=state,valid=live,offset=b['L']+13,prior=None),h,np.asarray(delta).copy()
