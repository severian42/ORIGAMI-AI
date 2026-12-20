"""Frozen MLX reader. Four local memory writes and one independent query write."""
import numpy as np
import mlx.core as mx
from .compositional import COLORS
from .residual_mlx import unit

class Memory:
    def __init__(self,model,t,kind,form=0):
        self.model=model
        self.kind=kind
        self.tokenizer=t
        self.embed=model.model.embed_tokens
        self.norm=model.model.norm if kind=='smol' else model.model.embedding_norm
        self.layers=model.layers
        self.depth=len(self.layers)//3
        enc=lambda s:t.encode(s,add_special_tokens=False).ids
        def one(s):
            j,=enc(s)
            return j
        self.codes=mx.array([one(' '+s) for s in COLORS])
        bos='<|begin_of_text|>' if kind=='smol' else '<|startoftext|>'
        # Every indexed location is a single neutral token. Neither answer nor query changes input IDs.
        template=bos+'Map: red=? blue=? green=? gold=?'
        tail=['\nInput=?\nOutput:', '\nStart=?\nNext color:', '\nWhat color follows ?\nAnswer:'][form]
        ids=[];pos=[]
        for j,s in enumerate((template+tail).split('?')):
            if j:pos.append(len(ids));ids.append(one('?'))
            ids+=enc(s)
        self.ids=mx.array(ids)[None,:];self.pos=pos;self.width=len(ids)
        self.pre=self.run(self.embed(self.ids),0,self.depth)
        mx.eval(self.pre)
    def run(self,x,lo,hi):
        for layer in self.layers[lo:hi]:
            x=layer(x,'causal' if self.kind=='smol' or layer.is_attention_layer else None)
        return x
    def init(self,seed):
        # Each value has an independent code at each site. No baked-in state-to-answer map.
        rng=np.random.default_rng(seed)
        return mx.array(rng.normal(size=(5,4,2048),scale=.010).astype('f'))
    def write(self,p,cards,query,cache=True):
        n=len(cards)
        x=mx.broadcast_to(self.pre,(n,self.width,2048)) if cache else self.run(self.embed(mx.broadcast_to(self.ids,(n,self.width))),0,self.depth)
        mem=p[mx.arange(4)[None,:],cards]
        current=p[4,query] if query.ndim==1 else query@p[4]
        delta=mx.concatenate([mem,current[:,None]],1)
        prev=x[:,self.pos].astype(mx.float32)
        new=unit(unit(prev)+delta)*mx.sqrt((prev*prev).sum(-1,keepdims=True)+1e-10)
        pieces=[];i=0
        for j,loc in enumerate(self.pos):
            pieces.extend([x[:,i:loc],new[:,j:j+1].astype(x.dtype)])
            i=loc+1
        pieces.append(x[:,i:])
        return mx.concatenate(pieces,1)
    def forward(self,p,cards,query,cache=True):
        x=self.write(p,cards,query,cache)
        h=self.norm(self.run(x,self.depth,len(self.layers))[:,-1])
        return self.embed.as_linear(h).astype(mx.float32),h.astype(mx.float32)
