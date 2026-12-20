"""Read directional evidence in an unmodified causal LFM3 pass."""
import numpy as np
from .induce import prepare,letters

LAYERS=(6,10,14,16,18,22)

def observe(r,cases):
    mx=r.mx
    batch=[prepare(r.t,c) for c in cases]
    opts=letters(r.t,len(cases[0]['options']))
    width=max(len(z['seq']) for z in batch)
    assert width<r.m.config.sliding_window and all(len(c['options'])==len(opts) for c in cases)
    n=len(batch);left=np.array([width-len(z['seq']) for z in batch])
    tokens=mx.array([[124893]*int(l)+v['seq'] for l,v in zip(left,batch)])
    axis=mx.arange(width)
    valid=axis[None,:]>=mx.array(left)[:,None]
    mask=((axis[None,:]<=axis[:,None])[None,:,:]&valid[:,None,:])|(axis[:,None]==axis[None,:])[None,:,:]
    spans=np.array([b['spans'] for b in batch])+left[:,None,None]
    def part(i):
        return (axis[None,:]>=mx.array(spans[:,i,0])[:,None])&(axis[None,:]<mx.array(spans[:,i,1])[:,None])
    source=part(0)
    weights=part(1).astype(mx.float32);weights=weights/weights.sum(1,keepdims=True)
    ends=np.c_[np.full(n,width-1),spans[:,1:,1]-1]
    idx=mx.array(ends)
    # Query groups are answer, question end, option ends and the mean across question positions.
    x=r.m.model.embed_tokens(tokens)
    blocks=[];latent=[]
    for i,(layer,cache) in enumerate(zip(r.m.layers,r.m.make_cache())):
        prev=x
        x=layer(x,mask[:,None] if layer.is_attention_layer else valid,cache)
        if i in LAYERS:
            att=layer.self_attn
            q=att.q_proj(layer.operator_norm(prev))
            q=att.q_norm(q.reshape(n,width,att.n_heads,att.head_dim))
            q=att.rope(q.transpose(0,2,1,3),0)
            q=q.reshape(n,att.n_kv_heads,-1,width,att.head_dim)
            k=cache.keys[:,:,:width]
            dot=((q@k[:,:,None].swapaxes(-1,-2))*att.scale).reshape(n,att.n_heads,width,width)
            # All retained queries come strictly after the entire passage.
            # Future option keys are never used in the source-conditioned rows.
            selected=mx.take_along_axis(dot,idx[:,None,:,None],axis=2).astype(mx.float32)
            qm=(dot.astype(mx.float32)*weights[:,None,:,None]).sum(2,keepdims=True)
            src=mx.concatenate([selected,qm],axis=2)
            src=mx.softmax(mx.where(source[:,None,None,:],src,-1.e9),axis=-1)
            last=mx.softmax(mx.where(valid[:,None,None,:],selected[:,:,:1,:],-1.e9),axis=-1)
            blocks.append(mx.concatenate([src,last],axis=2))
            if i in (14,22):
                latent.append((x.astype(mx.float32)*weights[:,:,None]).sum(1))
    h=r.m.model.embedding_norm(x[:,-1:])
    z=r.m.model.embed_tokens.as_linear(h[:,0]).astype(mx.float32)[:,mx.array(opts)]
    attn=mx.concatenate(blocks,axis=1).transpose(0,2,3,1)
    query=mx.stack(latent,axis=1)
    mx.eval(z,attn,query)
    view=np.asarray(attn);raw=np.asarray(z);q=np.asarray(query)
    assert np.isfinite(view).all() and np.isfinite(raw).all() and np.isfinite(q).all()
    assert np.max(np.abs(view.sum(2)-1))<1.e-4
    return [dict(logits=raw[j],attention=view[j,:,int(l):,:].copy(),query=q[j],positions=width)
            for j,l in enumerate(left)]
