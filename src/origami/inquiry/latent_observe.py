"""One causal trajectory with read-only span pooling and optional research interventions."""
import numpy as np
from .reader import ids
from .receiver_lfm import USER,A
from .induce import letters
DEPTHS=(0,3,7,11,15,19,23,24)

def encode(t,c,style=0):
    vs=c['items']
    if len(vs)!=7 or any(not isinstance(s,str) or not s.strip() or '<|' in s for s in vs):
        raise ValueError('Expected A, B, four anonymous examples and one target.')
    prefix=['Match the target to the example with the same meaning or category. The other examples are unlabeled. Reply A or B.',
            'Classify by intent or semantic group. Compare what each example actually means. Look past superficial word overlap. The target belongs to one group. Output only its letter.'][style]
    seq=ids(t,USER+prefix);spans=[]
    for title,v in zip(['A','B','Other','Other','Other','Other','Target'],vs):
        seq+=ids(t,'\n'+title+':')
        a=len(seq);seq+=ids(t,' '+v.strip());spans.append((a,len(seq)))
    seq+=ids(t,A+['Answer:','The correct letter is'][style])
    if len(seq)>224:raise ValueError('Limit of 224 prompt tokens exceeded')
    return dict(seq=seq,spans=spans)

def record(r,batch,patch=None,taps=True):
    mx=r.mx;m=r.m
    n=len(batch);width=max(len(b['seq']) for b in batch)
    left=np.array([width-len(b['seq']) for b in batch])
    spans=np.array([b['spans'] for b in batch])+left[:,None,None]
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
    def tap(x):
        return (W@x.astype(mx.float32)).reshape(n,2,7,-1).astype(mx.float16)
    if taps:states.append(tap(x))
    for i,(layer,cache) in enumerate(zip(m.layers,m.make_cache())):
        if patch is not None and i==patch[0]:
            # Research only, matched pairs. Never used in inference.
            where=use[:,patch[1],:,None]
            x=mx.where(where,x[mx.array(np.arange(n)^1)],x)
        prev=x
        x=layer(x,mask[:,None] if layer.is_attention_layer else valid,cache)
        if not taps:continue
        if i+1 in DEPTHS:states.append(tap(x))
        if i in (6,10,14,16,18,22):
            a=layer.self_attn
            q=a.q_proj(layer.operator_norm(prev)).reshape(n,width,a.n_heads,a.head_dim)
            q=a.rope(a.q_norm(q).transpose(0,2,1,3),0)
            idx=mx.concatenate([pos[:,:,1]-1,mx.full((n,1),width-1,dtype=pos.dtype)],axis=1)
            q=mx.take_along_axis(q,idx[:,None,:,None],axis=2)
            q=q.reshape(n,a.n_kv_heads,-1,8,a.head_dim)
            dot=((q@cache.keys[:,:,:width][:,:,None].swapaxes(-1,-2))*a.scale).reshape(n,a.n_heads,8,width)
            causal=(axis[None,None,:]<=idx[:,:,None])&valid[:,None,:]
            att=mx.softmax(mx.where(causal[:,None],dot.astype(mx.float32),-1.e9),axis=-1)
            heads.append((att@use.astype(mx.float32)[:,None].swapaxes(-1,-2)).astype(mx.float16))
    h=m.model.embedding_norm(x[:,-1:])
    scores=m.model.embed_tokens.as_linear(h[:,0])[:,mx.array(letters(r.t,2))].astype(mx.float32)
    if taps:
        H=mx.stack(states,1);attn=mx.concatenate(heads,1)
        mx.eval(scores,H,attn)
        out=dict(z=np.asarray(scores),h=np.asarray(H),a=np.asarray(attn))
    else:
        mx.eval(scores);out=dict(z=np.asarray(scores))
    assert all(np.isfinite(v).all() for v in out.values())
    return out
