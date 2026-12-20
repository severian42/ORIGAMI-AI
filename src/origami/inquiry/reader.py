"""Batchwise full-vocabulary chat reader with masked left padding. No model fitting."""
import numpy as np
from .search import chunks,sub

END=124900
LIMIT=224
STEPS=14

def ids(t,s):
    return t.encode(s,add_special_tokens=False).ids

def pack(t,case,pair):
    """Budget each source independently. Rank sentences, with the title always present."""
    q=case['question']
    qt=set(chunks(q))
    cols=[]
    for idx,other in (pair,pair[::-1]):
        doc=case['docs'][idx]
        term=chunks(case['docs'][other]['title'].split(' (')[0])
        sentences=doc['sentences']
        def key(j):
            s=chunks(sentences[j])
            return len(qt.intersection(s)) + 2*sub(term,s)+.6/(1+j)
        priority=sorted(range(len(sentences)),key=key,reverse=True)
        title=ids(t,doc['title']+':')[:19]
        room=74-len(title)
        selected=[]
        for j in priority:
            x=ids(t,' '+sentences[j].strip())
            if len(x)<=room or not selected or room>13:
                selected.append((j,x[:room]))
                room-=min(room,len(x))
            if room==0:break
        passage=title+sum((x for _,x in sorted(selected)),[])
        cols.append((passage,[j for j,x in sorted(selected)]))
    return cols

def render(t,case,cols,view='AB'):
    head=ids(t,'<|startoftext|><|im_start|>user\nUse the passages. Answer with only the shortest correct name or phrase, or yes or no. No explanation.\n')
    tail=ids(t,'\nQuestion: ')+ids(t,case['question'])[:34]+ids(t,'<|im_end|>\n<|im_start|>assistant\n<think></think>')
    assert len(head)+len(tail)<=LIMIT-149,(len(head),len(tail))
    src=[]
    for key in view:
        if src:src+=ids(t,'\n')
        src+=cols[0 if key=='A' else 1][0]
    return head+src[:LIMIT-len(head)-len(tail)]+tail

class Frozen:
    def __init__(self,m,t):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        if tree_flatten(m.trainable_parameters()) or m.training:raise ValueError('Frozen eval model required')
        if t.token_to_id('<|im_end|>')!=END or LIMIT+STEPS>=m.config.sliding_window:raise ValueError('Wrong checkpoint')
        self.m=m
        self.t=t
        self.mx=mx
    def prefill(self,seqs,total=None,cache=True):
        mx=self.mx
        n=total or max(map(len,seqs))
        if max(map(len,seqs))>n or n>LIMIT+STEPS:raise ValueError('Input too long')
        left=mx.array([n-len(s) for s in seqs])
        x=mx.array([[124893]*(n-len(s))+s for s in seqs])
        a=mx.arange(n)
        valid=a[None,:]>=left[:,None]
        mask=((a[None,:]<=a[:,None])[None,:,:]&valid[:,None,:])|(a[None,:]==a[:,None])[None,:,:]
        states=self.m.make_cache() if cache else [None]*len(self.m.layers)
        h=self.m.model.embed_tokens(x)
        for layer,c in zip(self.m.layers,states):
            h=layer(h,mask[:,None] if layer.is_attention_layer else valid,c)
        return self.m.model.embedding_norm(h),states,left

    def generate(self,seqs,limit=LIMIT):
        mx=self.mx
        h,caches,left=self.prefill(seqs,limit)
        h=h[:,-1:]
        words=[];probs=[]
        for j in range(STEPS):
            z=self.m.model.embed_tokens.as_linear(h[:,0]).astype(mx.float32)
            if j==0:first=z
            token=mx.argmax(z,axis=1)
            lp=z.max(1)-mx.logsumexp(z,axis=1)
            words.append(token);probs.append(lp)
            if j==STEPS-1:break
            mask=mx.arange(limit+j+1)[None,:]>=left[:,None]
            h=self.m.model.embed_tokens(token[:,None])
            for layer,c in zip(self.m.layers,caches):
                h=layer(h,mask[:,None,None,:] if layer.is_attention_layer else None,c)
            h=self.m.model.embedding_norm(h)
        w=mx.stack(words,1);p=mx.stack(probs,1)
        mx.eval(w,p);mx.synchronize()
        return np.asarray(w),np.asarray(p),first

    def result(self,words,probs):
        ids=words.tolist()
        count=ids.index(END)+1 if END in ids else len(ids)
        return dict(answer=self.t.decode(ids[:count]).strip(),tokens=ids[:count],
                    logp=probs[:count].tolist(),ended=END in ids)


def proposals(t,case,key,cols):
    ab=render(t,case,cols)
    ba=render(t,case,cols,'BA')
    titles=' / '.join(case['docs'][i]['title'] for i in key)
    focus=ids(t,'\nCheck the link: '+titles)[:22]
    lead=ids(t,'<|startoftext|><|im_start|>user\nUse both texts. Give only the short answer.\n')
    tail=focus+ids(t,'\nQuestion: ')+ids(t,case['question'])[:34]+ids(t,'<|im_end|>\n<|im_start|>assistant\n<think></think>')
    available=LIMIT-len(lead)-len(tail)-1
    z=lead+cols[0][0][:available//2]+ids(t,'\n')+cols[1][0][:available-available//2]+tail
    return [ab,ba,z]
