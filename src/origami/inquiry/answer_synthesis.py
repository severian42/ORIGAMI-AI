"""Answer-free evidence compilation. No target, option text or code enters the constructor."""
from pathlib import Path
import json,numpy as np
from . import autonomous_memory as m
from .autonomous_graph import unit,route,select,contrast,via_edges,cosine,features
from .semantic_memory import _Growing,_ids

NEUTRAL=' The customer needs help with the specific issue described in the messages above.'
NOTE='<|startoftext|><|im_start|>user\nMatch the intent of this customer message:'
BLOCKS=(3,7,11,15)

def assets(path):
    path=Path(path)
    return dict(params=dict(np.load(path/'params.npz')),settings=json.loads((path/'choices.json').read_text()),fit=dict(np.load(path/'transfer.npz')))

def partition(p,tools,external=None,graph='mini'):
    X={'mini':cosine(external)[...,None]} if graph=='mini' else features(p['h'],tools['params']['center'])
    return via_edges(X,tools['settings']['graph'][graph],tools['params'])[0]

def routing(q,tools):
    params={k[4:]:v for k,v in tools['params'].items() if k.startswith('tap_route')}
    return route(q['h'],params,tools['settings']['role']['tap'])

def map_messages(p,fit):
    x=(p['h'][:,1:5,0].astype('f')-fit['center'])/fit['size'][None,:,None,None]
    # Four inputs and four outputs in every residual coordinate.
    y=np.einsum('nlid,dlk->nkid',x,fit['W'],optimize=False)
    return dict(raw=unit(x),learned=unit(y))

def pool(x,v,kind):
    v=np.asarray(v,dtype='f')
    if kind=='contrast':w=v-v.mean(1,keepdims=True)
    elif kind=='positive':w=v
    else:raise ValueError(kind)
    w=w/np.maximum(1e-6,np.abs(w).sum(1,keepdims=True))
    z=np.einsum('ni,nid->nd',w,x)
    return np.where(np.linalg.norm(z,axis=1,keepdims=True)>1e-5,unit(z),0.)

def donor(v,similarity,method):
    if method=='peak':return v.argmax(1)
    if method!='medoid':raise ValueError(method)
    # Reward high membership and being representative within that membership.
    w=v/np.maximum(1e-6,v.sum(1,keepdims=True))
    support=(similarity@w[:,:,None])[:,:,0]
    return (v*(.5+.5*support)).argmax(1)

def build(model,t,p,q,G,v,sim,bank,fit,spec):
    """Finish the note before any caller can supply choices. Preserve the original cache."""
    import mlx.core as mx
    source=spec['source'];op=spec['op']
    n=len(G)
    b=m.bind(p,q,contrast(v) if op=='value' else None,'value',spec['gain'])
    empty=np.zeros((n,2048),dtype='f')
    if source=='none':return b,dict(direction=empty,index=np.full(n,-1),tokens=0,pads=0,hidden=empty,delta=np.zeros(n))
    idx=donor(v,sim,source) if source!='neutral' else np.full(n,-1)
    # Matched bottleneck for all synthesis and text extraction arms.
    # Remove historical keys and reset convolution and rotary position.
    isolated=spec.get('isolated',True)
    if isolated:
        b=dict(kv=[(mx.zeros_like(row[0]),) if len(row)==1 else row for row in b['kv']],
               valid=mx.zeros_like(b['valid']),offset=mx.zeros_like(b['offset']))
    lead=_ids(t,NOTE if isolated else 'Use this example to identify the requested customer intent in context:')
    suffix=_ids(t,'\n')
    if len(lead)!=12:raise ValueError(f'bad length {len(lead)}')
    seq=[lead+_ids(t,' '+g[j].strip() if j>=0 else NEUTRAL)+suffix for g,j in zip(G,idx)]
    width=len(lead)+14+len(suffix)
    if any(len(s)>width for s in seq):raise ValueError('Note exceeds 14 content tokens')
    lens=mx.array([len(s) for s in seq])
    x=model.model.embed_tokens(mx.array([s+[124893]*(width-len(s)) for s in seq]))
    live=mx.arange(width)[None,:]<lens[:,None]
    writable=(mx.arange(width)[None,:]<lens[:,None]-len(suffix))&(mx.arange(width)[None,:]>=len(lead))
    L=b['valid'].shape[1]
    valid=mx.concatenate([b['valid'],live],1)
    mask=valid[:,None,:]&(mx.arange(L+width)[None,:]<=L+mx.arange(width)[:,None])[None]
    store=[];direction=empty;delta=mx.zeros((n,))
    if op=='vector':
        li=BLOCKS.index(spec['layer'])
        direction=pool(bank[spec['basis']][:,li],v,spec['pool'])
        if not np.isfinite(direction).all():raise ValueError('Nonfinite vector')
    def norm(z):return mx.sqrt((z*z).sum(-1,keepdims=True)+1e-12)
    for i,(layer,row,c) in enumerate(zip(model.layers,b['kv'],model.make_cache()),1):
        if layer.is_attention_layer:
            cache=_Growing(*row);cache.offset=b['offset']
            x=layer(x,mask[:,None],cache)
            store.append(cache.updated)
        else:
            c[0]=row[0]
            c.lengths=mx.array([len(s) for s in seq])
            x=layer(x,live,c)
            store.append((c[0],))
        if op=='vector' and i==spec['layer']:
            old=x.astype(mx.float32)
            change=mx.array(direction)[:,None,:]*float(fit['size'][li]*spec['gain'])
            new=old+change
            new=new*(norm(old)/norm(new))
            x=mx.where(writable[:,:,None],new.astype(x.dtype),x)
            delta=(norm(x.astype(mx.float32)-old)[:,:,0]*writable).sum(1)/writable.sum(1)
        if i==19:
            hidden=(x.astype(mx.float32)*writable[:,:,None]).sum(1)/writable.sum(1,keepdims=True)
    mx.eval(delta,hidden,valid,*[a for row in store for a in row])
    assert lens.tolist()==list(map(len,seq))
    state=dict(kv=store,offset=b['offset']+lens,valid=valid,prior=None)
    return state,dict(direction=direction,index=idx,tokens=sum(map(len,seq)),pads=n*width,hidden=m._host(hidden),delta=np.asarray(delta).copy())

def phrase(model,t,state,steps=10):
    """No options. Unconstrained vocabulary greedy completion with fixed work after EOS."""
    import mlx.core as mx
    if not 1<=steps<=24:raise ValueError('Invalid completion budget')
    n,L=state['valid'].shape
    seq=_ids(t,'\nName the requested intent in one short phrase.<|im_end|>\n<|im_start|>assistant\n<think></think>\nThe customer wants to')
    tokens=mx.array([seq]*n)
    kv=list(state['kv']);generated=[];used=0
    for _ in range(steps):
        x=model.model.embed_tokens(tokens);w=x.shape[1]
        valid=mx.concatenate([state['valid'],mx.ones((n,used+w),dtype=mx.bool_)],1)
        mask=valid[:,None,:]&(mx.arange(L+used+w)[None,:]<=L+used+mx.arange(w)[:,None])[None]
        for i,(layer,row,c) in enumerate(zip(model.layers,kv,model.make_cache())):
            if layer.is_attention_layer:
                cache=_Growing(*row);cache.offset=state['offset']+used
                x=layer(x,mask[:,None],cache)
                kv[i]=cache.updated
            else:
                c[0]=row[0];x=layer(x,None,c);kv[i]=(c[0],)
        logits=model.model.embed_tokens.as_linear(model.model.embedding_norm(x[:,-1]))
        tokens=mx.argmax(logits,axis=1)[:,None]
        mx.eval(tokens);generated.append(tokens);used+=w
    ids=np.asarray(mx.concatenate(generated,1)).copy()
    eos=_ids(t,'<|im_end|>')[0]
    return ids,[t.decode(r[:r.index(eos)] if eos in r else r).strip() for r in ids.tolist()],used*n


def decode(model,t,state,batch,digits=False):
    import mlx.core as mx
    n,L=state['valid'].shape
    enc=[m.options(t,a,digits) for a in batch]
    w=max(len(s) for s,_ in enc)
    if len(batch)!=n or w>144:raise ValueError('Context or batch mismatch')
    # Padding and hidden history are not positions in the active context.
    # No sliding truncation is needed when every real row is fully in the window.
    real=np.array(state['valid'].sum(1).tolist())+np.array([len(seq) for seq,_ in enc])
    if np.any(real>model.config.sliding_window):raise ValueError('Active context exceeds sliding window')
    x=model.model.embed_tokens(mx.array([s+[124893]*(w-len(s)) for s,_ in enc]))
    valid=mx.concatenate([mx.broadcast_to(state['valid'][:,None,:],(n,w,L)),
        mx.broadcast_to(mx.arange(w)[:,None]>=mx.arange(w)[None,:],(n,w,w))],2)
    b=state['prior'] if state['prior'] is not None else mx.zeros((n,L))
    mask=mx.where(valid,mx.concatenate([b,mx.zeros((n,w))],1)[:,None,:],-1e9).astype(x.dtype)
    for layer,row,c in zip(model.layers,state['kv'],model.make_cache()):
        if layer.is_attention_layer:
            cache=m._Prefix(*row)
            cache.offset=state['offset']
            x=layer(x,mask[:,None],cache)
        else:
            c[0]=row[0];x=layer(x,None,c)
    pos=mx.array([len(s)-1 for s,_ in enc])
    z=model.model.embed_tokens.as_linear(model.model.embedding_norm(x[mx.arange(n),pos]))
    codes=mx.array(enc[0][1])
    scores=z[:,codes].astype(mx.float32)
    top=mx.argmax(z,axis=1)
    mx.eval(scores,top)
    if not np.isfinite(np.asarray(scores)).all():raise ValueError('Invalid logits')
    return np.asarray(scores).copy(),np.asarray(top).copy(),np.asarray(codes).copy(),n*w,sum(len(s) for s,_ in enc)
