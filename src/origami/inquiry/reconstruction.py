"""One greedy stream. All key tensors come from that stream's own KV cache."""
import numpy as np
from .reader import LIMIT, STEPS, END, ids, pack
from .synthesis import direct, result
from .commitment import address
from .search import pair, chunks

LAYERS=(10,14,18,22)
HEADS=16*len(LAYERS)
K=20
# A copy distribution, its one-position continuation, and two centered interactions.
GROUPS={'text':15, 'pointer':15+2*HEADS, 'orig':15+4*HEADS}


def prepare(t,c,walk):
    """Map evidence coordinates into the unmodified G42 completion prompt."""
    key=pair(c,walk)
    path=address(c,key)
    prompt=direct(t,c,key,'completion')
    cols=pack(t,c,key)
    tail=ids(t,'\nQ: ')+ids(t,c['question'])[:34]+ids(t,'\nA:')
    lead=ids(t,'<|startoftext|>Answer questions briefly using the facts.\nFacts: Rome is the capital of Italy.\nQ: What is the capital of Italy?\nA: Rome\n\nFacts: ')
    n=LIMIT-len(lead)-len(tail)-1
    i=min(len(cols[0][0]),max(n//2,n-len(cols[1][0])))
    parts=[cols[0][0][:i],cols[1][0][:n-i]]
    assert prompt==lead+parts[0]+ids(t,'\n')+parts[1]+tail
    # columns: context, query, document, title, endpoint, rival, anchor
    marks=np.zeros((LIMIT,7),np.float32)
    start=LIMIT-len(prompt)+len(lead)
    for idx,(doc,(tok,jj),part) in enumerate(zip(key,cols,parts)):
        d=c['docs'][doc]
        title_len=len(ids(t,d['title']+':')[:19])
        stop=start+len(part)
        marks[start:stop,0]=1
        marks[start:stop,2]=idx+1
        marks[start:min(stop,start+title_len),3]=1
        # Match fragments by token sequence, since pack may cut a sentence before
        # restoring original order. Recreate its original priority to recover sizes.
        query=set(chunks(c['question']))
        from .search import sub
        other=chunks(c['docs'][key[1-idx]]['title'].split(' (')[0])
        def priority(j):
            words=chunks(d['sentences'][j])
            return len(query.intersection(words))+2*sub(other,words)+.6/(1+j)
        room=74-title_len
        sizes={}
        for j in sorted(jj,key=priority,reverse=True):
            size=min(room,len(ids(t,' '+d['sentences'][j].strip())))
            sizes[j]=size;room-=size
        cursor=start+title_len
        for j in jj:
            b=min(stop,cursor+sizes[j])
            assert tok[cursor-start:cursor-start+sizes[j]]==ids(t,' '+d['sentences'][j].strip())[:sizes[j]]
            for field,h in [('end',4),('rival',5),('start',6)]:
                if path[field]==(doc,j):marks[cursor:b,h]=1
            cursor+=sizes[j]
        start=stop+1
    marks[LIMIT-len(tail)+len(ids(t,'\nQ: ')):LIMIT-len(ids(t,'\nA:')),1]=1
    return dict(pair=key,prompt=prompt,marks=marks,path=path)


def inputs(r,batch):
    mx=r.mx
    tokens=mx.array([[124893]*(LIMIT-len(b['prompt']))+b['prompt'] for b in batch])
    valid=mx.arange(LIMIT)[None,:]>=mx.array([LIMIT-len(b['prompt']) for b in batch])[:,None]
    return tokens,valid,mx.array(np.stack([b['marks'] for b in batch]))


def forward(r,tokens,valid,states,n,tap=True):
    """A single normal LFM3 forward plus read-only projections at scored positions."""
    mx=r.mx
    m=r.m
    width=tokens.shape[1]
    if width>1:
        a=mx.arange(width)
        mask=((a[None,:]<=a[:,None])[None,:,:]&valid[:,None,:])|(a[None,:]==a[:,None])[None,:,:]
        mask=mask[:,None]
    else:mask=valid[:,None,None,:]
    x=m.model.embed_tokens(tokens)
    pointer=[]
    for index,(layer,cache) in enumerate(zip(m.layers,states)):
        before=x
        x=layer(x,mask if layer.is_attention_layer else (valid if width>1 else None),cache)
        if tap and index in LAYERS:
            att=layer.self_attn
            # Recompute ONLY the small query projection on the scored row(s).
            # No additional layer pass. Restrict all keys to the original prompt.
            q=att.q_proj(layer.operator_norm(before[:,-n:]))
            q=att.q_norm(q.reshape(len(tokens),n,att.n_heads,att.head_dim))
            q=att.rope(q.transpose(0,2,1,3),cache.offset-n)
            q=q.reshape(len(tokens),att.n_kv_heads,-1,n,att.head_dim)
            keys=cache.keys[:,:,:LIMIT,:]
            dot=(q@keys[:, :, None].swapaxes(-1,-2))*att.scale
            pointer.append(dot.reshape(len(tokens),att.n_heads,n,LIMIT))
    h=m.model.embedding_norm(x[:,-n:])
    z=m.model.embed_tokens.as_linear(h).astype(mx.float32)
    return z,mx.concatenate(pointer,axis=1).transpose(0,2,3,1) if pointer else None


def top(mx,z):
    k=mx.argpartition(-z,K-1,axis=-1)[...,:K]
    raw=mx.take_along_axis(z,k,axis=-1)
    order=mx.argsort(-raw,axis=-1)
    return mx.take_along_axis(k,order,-1),mx.take_along_axis(raw,order,-1)


def design(mx,token,marks,previous,step,k,raw,ptr,group,control='normal'):
    """Read response to the proposed endpoint vs alternative in each attention head."""
    match=(k[...,None]==token[:,None,None,:]).astype(mx.float32)
    e=marks[:,:,0]
    doc=marks[:,:,2]
    prev=mx.roll(token,1,axis=1)
    contiguous=((doc==mx.roll(doc,1,axis=1))&(doc!=0)).astype(mx.float32)
    look=(prev[:,None,:]==previous[:,:,None]).astype(mx.float32)*contiguous[:,None,:]
    def present(i):
        return mx.minimum((match*marks[:,None,None,:,i]).sum(-1),1.)
    stop=((k==207)|(k==8)|(k==END)|(k==318)).astype(mx.float32)
    gap=raw-raw[...,:1]
    first=(step==0).astype(mx.float32)+mx.zeros_like(gap)
    txt=mx.stack([gap, gap*first,stop,stop*first,stop*mx.minimum(step/6,1.),
                  present(0),present(1),present(3),present(4),present(5),present(6),
                  mx.minimum((match*look[:,:,None,:]).sum(-1),1.),
                  (match*e[:,None,None,:]).sum(-1)**.5,
                  mx.minimum((match*(doc==2)[:,None,None,:]).sum(-1),1.),
                  ((k==18171)|(k==17550)|(k==794)|(k==2752)).astype(mx.float32)],axis=-1)
    if group=='text':return txt
    mass=mx.softmax(mx.where(e[:,None,:,None]>0,ptr.astype(mx.float32),-1.e9),axis=2)
    shifted=mx.roll(mass,1,axis=2)*contiguous[:,None,:,None]
    if control=='shuffle':
        mass=mx.roll(mass,17,axis=2)
        shifted=mx.roll(shifted,17,axis=2)
    copy=match@mass
    cont=match@shifted
    blocks=[txt,mx.log1p(100*copy),mx.log1p(100*cont)]
    if group=='orig':
        # Nuisance baseline = expected role under within-evidence reassignment.
        # Covariance of the candidate indicator with signed role in each head.
        role=marks[:,:,4]-marks[:,:,5]
        if control=='reverse':role=-role
        if control=='rotate':role=mx.roll(role,23,axis=1)*e
        def cov(w,p):
            rw=w*role[:,None,:,None]
            mu=rw.sum(axis=2,keepdims=True)/mx.maximum(w.sum(axis=2,keepdims=True),1.e-7)
            z=(match@rw)-p*mu
            return mx.sign(z)*mx.log1p(100*mx.abs(z))
        blocks.extend([cov(mass,copy),cov(shifted,cont)])
    return mx.concatenate(blocks,axis=-1)


def generate(reader,batch,policy,control='normal'):
    """One prompt per question, one evolving cache, no proposal branches."""
    mx=reader.mx
    token,valid,marks=inputs(reader,batch)
    states=reader.m.make_cache()
    group=policy['group']
    w=mx.array(policy['w'],dtype=mx.float32)
    if control=='remove':w=w[:GROUPS['pointer']];group='pointer'
    x=token; ys=[];ps=[];native=[];margins=[]
    for step in range(STEPS):
        z,ptr=forward(reader,x,valid,states,1,group!='text')
        k,raw=top(mx,z)
        f=design(mx,token,marks,x[:,-1:],mx.array([[[step]]]),k,raw,ptr,group,control)
        if 'first' in policy:
            gain=policy['first'] if step==0 else policy['later']
            s=raw+gain*(f@w)+(0. if step==0 else policy['stop'])*f[...,2]
        else:
            s=raw+f@w
        arg=mx.argmax(s,axis=-1)
        y=mx.take_along_axis(k,arg[...,None],axis=2)[...,0]
        lp=mx.take_along_axis(z,y[...,None],axis=2)[...,0]-mx.logsumexp(z,axis=-1)
        ys.append(y);ps.append(lp);native.append(mx.argmax(z,axis=-1))
        margins.append(s.max(-1)-s[...,0])
        x=y
        valid=mx.concatenate([valid,mx.ones_like(y,dtype=mx.bool_)],axis=1)
    arrays=[mx.concatenate(v,axis=1) for v in [ys,ps,native,margins]]
    mx.eval(*arrays)
    rows=[]
    for rec,y,p,base,delta in zip(batch,*[np.asarray(v) for v in arrays]):
        item=result(reader,y,p)
        size=len(item['tokens'])
        item.update(pair=rec['pair'],prompt=rec['prompt'],native=base[:size].tolist(),margin=delta[:size].tolist())
        rows.append(item)
    return rows
