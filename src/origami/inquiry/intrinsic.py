"""Feedback before the final nine frozen blocks. One causal trajectory per branch."""
import time,json
from pathlib import Path
import numpy as np
from .reader import Frozen,ids
from .receiver_lfm import USER,A
from .induce import letters
from .intrinsic_features import measure,predict
from .latent_graph import edge_score,quotient,cavity

def encode(t,c,task='intent',style=0):
    if task not in ('intent','emotion'):raise ValueError('Unknown task')
    vs=c['items']
    if len(vs)!=7 or any(not isinstance(v,str) or not v.strip() or '<|' in v for v in vs):
        raise ValueError('Expected A, B, four unlabeled neighbors and one target')
    meaning='emotion' if task=='emotion' else 'meaning or category'
    seq=ids(t,USER+'Match the target to the example with the same '+meaning+'. The other examples are unlabeled. Reply A or B.')
    spans=[];labels=[]
    for title,v in zip(['A','B','Other','Other','Other','Other','Target'],vs):
        seq+=ids(t,'\n'+title+':')
        labels.append(len(seq)-2)
        a=len(seq);seq+=ids(t,' '+v.strip());spans.append((a,len(seq)))
    assert all(seq[i]==z for i,z in zip(labels[:2],letters(t,2)))
    seq+=ids(t,[A+'Answer: (',A+'Answer:', '\nWhich of (A) and (B) is closer to the target?'+A+'Answer: ('][style])
    if len(seq)>224:raise ValueError('Prompt exceeds the 224 token test limit')
    return dict(seq=seq,spans=spans,labels=labels[:2])

class PrefixKV:
    def __init__(self,k,v):
        self.keys=k;self.values=v;self.offset=k.shape[2]
    def update_and_fetch(self,k,v):
        import mlx.core as mx
        return mx.concatenate([self.keys,k],2),mx.concatenate([self.values,v],2)

def prepare(r,batch,tap=True):
    mx=r.mx;m=r.m
    n=len(batch);width=max(len(b['seq']) for b in batch)
    left=np.array([width-len(b['seq']) for b in batch])
    spans=np.array([b['spans'] for b in batch])+left[:,None,None]
    assert len(set(spans[:,-1,1]))==1
    cut=int(spans[0,-1,1])
    label=np.array([b['labels'] for b in batch])+left[:,None]
    tokens=mx.array([[124893]*int(l)+v['seq'] for l,v in zip(left,batch)])
    axis=mx.arange(width)
    valid=axis[None,:]>=mx.array(left)[:,None]
    mask=((axis[None,:]<=axis[:,None])[None,:,:]&valid[:,None,:])|(axis[:,None]==axis[None,:])[None,:,:]
    pos=mx.array(spans)
    use=(axis[None,None,:]>=pos[:,:,0,None])&(axis[None,None,:]<pos[:,:,1,None])
    pool=use.astype(mx.float32);pool=pool/pool.sum(2,keepdims=True)
    last=axis[None,None,:]==pos[:,:,1,None]-1
    W=mx.concatenate([pool,last.astype(mx.float32)],1)
    x=m.model.embed_tokens(tokens);states=[];heads=[]
    def take(x):return (W@x.astype(mx.float32)).reshape(n,2,7,-1).astype(mx.float16)
    if tap:states.append(take(x))
    caches=m.make_cache()
    for i in range(15):
        layer=m.layers[i];cache=caches[i];prev=x
        x=layer(x,mask[:,None] if layer.is_attention_layer else valid,cache)
        if not tap:continue
        if i in (2,6,10,14):states.append(take(x))
        if i in (6,10,14):
            a=layer.self_attn
            q=a.q_proj(layer.operator_norm(prev)).reshape(n,width,a.n_heads,a.head_dim)
            q=a.rope(a.q_norm(q).transpose(0,2,1,3),0)
            idx=pos[:,:,1]-1
            q=mx.take_along_axis(q,idx[:,None,:,None],axis=2).reshape(n,a.n_kv_heads,-1,7,a.head_dim)
            dot=((q@cache.keys[:,:,:width][:,:,None].swapaxes(-1,-2))*a.scale).reshape(n,a.n_heads,7,width)
            causal=(axis[None,None,:]<=idx[:,:,None])&valid[:,None,:]
            att=mx.softmax(mx.where(causal[:,None],dot.astype(mx.float32),-1.e9),axis=-1)
            heads.append((att@use.astype(mx.float32)[:,None].swapaxes(-1,-2)).astype(mx.float16))
    # All future tail operations are independent once prefix K/V and conv states are known.
    prefix=x[:,:cut,:];tail=x[:,cut:,:];stash=[]
    for i in range(15,24):
        layer=m.layers[i];cache=caches[i]
        prefix=layer(prefix,mask[:,None,:cut,:cut] if layer.is_attention_layer else valid[:,:cut],cache)
        if layer.is_attention_layer:stash.append((cache.keys[:,:,:cut],cache.values[:,:,:cut]))
        else:stash.append((cache[0],))
    lab=axis[None,None,:]==mx.array(label)[:,:,None]
    def direction(u):return u[:,1].astype(mx.float32)-u[:,0].astype(mx.float32)
    masks=mx.stack([direction(use),direction(lab),direction(lab|use[:,:2])],1)
    raw=None
    if tap:
        H=mx.stack(states,1);at=mx.concatenate(heads,1)
        mx.eval(H,at,tail,*[v for group in stash for v in group])
        raw=dict(h=np.asarray(H),a=np.asarray(at))
    return dict(raw=raw,n=n,width=width,tail=tail,stash=stash,masks=masks,mask=mask[:,cut:,:])

def norm(x,mx):return mx.sqrt(mx.sum(x*x,axis=-1,keepdims=True)+1.e-12)

def finish(r,p,arms):
    # Each arm contains only its intervention parameters and estimated evidence.
    mx=r.mx;m=r.m;n=p['n'];count=len(arms)
    def rep(v):return mx.tile(v,(count,)+(1,)*(v.ndim-1)) if count>1 else v
    x=rep(p['tail']);valid=rep(p['mask'])
    gains=np.stack([a['gain']*a['signal'] for a in arms]).astype('f')
    masks=mx.concatenate([p['masks'][:,{'text':0,'label':1,'both':2}.get(a['site'],0)] for a in arms],0)
    lm=[a['site'] in ('shift','orthogonal') for a in arms]
    if any(lm):
        h=p['raw']['h'][:,-1,0].astype('f')
        axis=h[:,1]-h[:,0]
        rand=np.roll(axis,171,axis=1)
        rand-=axis*((axis*rand).sum(1,keepdims=True)/(1.e-9+(axis*axis).sum(1,keepdims=True)))
        vec=mx.array(np.concatenate([rand if a['site']=='orthogonal' else axis for a in arms]))[:,None]
        amp=mx.array((gains*np.array(lm)[:,None]).ravel())[:,None,None]
        old=x[:,:1].astype(mx.float32)
        update=vec*amp*norm(old,mx)/norm(vec,mx)
        new=old+update
        new=mx.where(amp==0,old,new*norm(old,mx)/norm(new,mx))
        x=mx.concatenate([new.astype(x.dtype),x[:,1:]],1)
    caches=m.make_cache()
    for i,group in enumerate(p['stash'],15):
        layer=m.layers[i]
        if layer.is_attention_layer:
            cache=PrefixKV(rep(group[0]),rep(group[1]))
            weights=np.array([int(a.get('lo',16)<=i<=a.get('hi',22) and not lm[j]) for j,a in enumerate(arms)])
            bias=mx.array((gains*weights[:,None]).astype('f').ravel())[:,None,None]*masks[:,None,:]
            mask=mx.where(valid,bias,-1.e9).astype(x.dtype)
            x=layer(x,mask[:,None],cache)
        else:
            cache=caches[i];cache[0]=rep(group[0])
            x=layer(x,None,cache)
    h=m.model.embedding_norm(x[:,-1:])
    z=m.model.embed_tokens.as_linear(h[:,0])[:,mx.array(letters(r.t,2))].astype(mx.float32)
    mx.eval(z)
    out=np.asarray(z).reshape(count,n,2)
    assert np.isfinite(out).all()
    return out

def signals(X,models,keys):
    out={}
    for k in keys:
        if k=='zero':out[k]=np.zeros(len(X['rich']));continue
        m=models.get(k,models['orig_loop'])['spec']
        if k=='one':m=dict(m,steps=1)
        if k=='deep':m=dict(m,steps=8)
        if k=='uncentered':m=dict(m,rho=0.)
        v=predict(X,m,'rotate' if k=='rotate' else 'normal')
        out[k]=np.tanh(2*v/m['div'])
    return out
