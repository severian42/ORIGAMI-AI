"""Memory primitive. Four possible input sites. A Boolean write mask excludes distractors."""
import numpy as np
import mlx.core as mx
from .compositional_mlx import Memory,unit

class ProtectedReceiver(Memory):
    def __init__(self,model,t,kind,form=0):
        super().__init__(model,t,kind)
        enc=lambda s:t.encode(s,add_special_tokens=False).ids
        bos='<|begin_of_text|>' if kind=='smol' else '<|startoftext|>'
        text=bos+'Register: A=? B=? C=? D=?'+['\nOutput:', '\nResult:', '\nWhich color?\nAnswer:', '\nNext color:'][form]
        ids=[];pos=[]
        for j,s in enumerate(text.split('?', 4)):
            if j:pos.append(len(ids));ids.append(enc('?')[0])
            ids.extend(enc(s))
        self.ids=mx.array(ids)[None,:];self.pos=pos;self.width=len(ids)
        self.pre=self.run(self.embed(self.ids),0,self.depth)
        mx.eval(self.pre)
    def init(self,seed):
        return super().init(seed)[:4]
    def inject(self,p,values,mask,cache):
        n=len(values)
        x=mx.broadcast_to(self.pre,(n,self.width,2048)) if cache else self.run(self.embed(mx.broadcast_to(self.ids,(n,self.width))),0,self.depth)
        old=x[:,self.pos].astype(mx.float32)
        d=p[mx.arange(4)[None,:],values]
        norm=mx.sqrt((old*old).sum(-1,keepdims=True)+1e-10)
        v=unit(unit(old)+d)*norm
        new=mx.where(mx.array(mask)[None,:,None],v.astype(x.dtype),x[:,self.pos])
        pieces=[];i=0
        for j,loc in enumerate(self.pos):
            pieces.extend([x[:,i:loc],new[:,j:j+1]])
            i=loc+1
        return mx.concatenate(pieces+[x[:,i:]],1)
    def primitive(self,p,values,mask=(1,1,0,0),cache=True):
        x=self.inject(p,values,mask,cache)
        h=self.norm(self.run(x,self.depth,len(self.layers))[:,-1])
        return self.embed.as_linear(h).astype(mx.float32)
