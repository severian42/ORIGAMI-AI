"""Frozen two-route receiver. The summary slot precedes both questions."""
import numpy as np
import mlx.core as mx

QUESTIONS=['Are the numbers the same?', 'Are the numbers different?',
           'Do the two desks agree?', 'Do the two desks disagree?']
WORDS=[' unknown',' different',' same']
def unit(x):return x/mx.sqrt((x*x).sum(-1,keepdims=True)+1.e-10)
class Receiver:
    def __init__(self,model,t,kind):
        self.model=model
        self.kind=kind
        self.norm=model.model.norm if kind=='smol' else model.model.embedding_norm
        self.embed=model.model.embed_tokens
        self.layers=model.layers
        ids=lambda s:t.encode(s,add_special_tokens=False).ids
        def single(s):
            a,=ids(s)
            return a
        self.codes=mx.array([single(' No'),single(' Yes')])
        bos='<|begin_of_text|>' if kind=='smol' else '<|startoftext|>'
        self.notes=mx.array([ids(bos+f'Desk A chose number {1+i//2}. Desk B chose number {1+i%2}.\nThe numbers are')+[single(w)] for w in WORDS for i in range(4)])
        self.pos=self.notes.shape[1]-1
        self.suffix=[ids('.\n'+q+' Reply Yes or No.\nAnswer:') for q in QUESTIONS]
        self.cache={}
    def run(self,x,lo,hi):
        for layer in self.layers[lo:hi]:
            x=layer(x,'causal' if self.kind=='smol' or layer.is_attention_layer else None)
        return x
    def bank(self,depth,q):
        if (depth,q) not in self.cache:
            suf=mx.array([self.suffix[q]]*12)
            ids=mx.concatenate([self.notes,suf],1)
            h=self.run(self.embed(ids),0,depth)
            mx.eval(h)
            self.cache[depth,q]=(h,ids)
        return self.cache[depth,q]
    def logits(self,h):
        return self.embed.as_linear(self.norm(h[:,-1]))[:,self.codes].astype(mx.float32)
    def edit(self,depth,q,route,signal,gain,mode='chord'):
        h,_=self.bank(depth,q)
        x=h[route];p=self.pos
        a=x[:,p].astype(mx.float32)
        if mode=='learned':
            d=signal
        else:
            # Fixed calibration contexts for each possible route pair. Never use test labels.
            lo=h[route+4,p].astype(mx.float32)
            hi=h[route+8,p].astype(mx.float32)
            u=(signal[:,None]+1)*.5
            if mode=='chord':d=u*unit(hi)+(1.-u)*unit(lo)-unit(a)
            elif mode=='contrast':d=(unit(hi)-unit(lo))*signal[:,None]*.5
            elif mode=='null':d=mx.zeros_like(a)
            else:raise ValueError(mode)
        v=unit(unit(a)+gain*d)*mx.sqrt((a*a).sum(-1,keepdims=True)+1e-10)
        if gain==0:v=a
        return mx.concatenate([x[:,:p],v[:,None].astype(h.dtype),x[:,p+1:]],1)
    def read(self,depth,q,route,signal,gain,mode='chord'):
        return self.logits(self.run(self.edit(depth,q,route,signal,gain,mode),depth,len(self.layers)))

class SplitReceiver(Receiver):
    """Independent local writes. No multiplication, comparison, or fused summary."""
    def split(self,depth,q,route,p,mask=(1.,1.)):
        bank,_=self.bank(depth,q)
        x=bank[route]
        # Recover the two digit locations from the fixed template, independent of the input.
        left,right=self.slots
        out=[]
        for j,loc in enumerate((left,right)):
            bit=route//2 if j==0 else route%2
            base=x[:,loc].astype(mx.float32)
            delta=(2*bit-1)[:,None]*p[j]*mask[j]
            v=unit(unit(base)+delta)*mx.sqrt((base*base).sum(-1,keepdims=True)+1e-10)
            out.append(v[:,None].astype(x.dtype) if mask[j] else x[:,loc:loc+1])
        return mx.concatenate([x[:,:left],out[0],x[:,left+1:right],out[1],x[:,right+1:]],1)
    def __init__(self,model,t,kind):
        super().__init__(model,t,kind)
        a=np.asarray(self.notes)
        self.slots=tuple(int(np.flatnonzero(a[0]!=a[j]).item()) for j in (2,1))
    def answer(self,depth,q,route,p,mask=(1.,1.)):
        x=self.split(depth,q,route,p,mask)
        return self.logits(self.run(x,depth,len(self.layers)))

class LiveReceiver(SplitReceiver):
    """Recompute both questions end to end without a response lookup."""
    def issue(self,route,depth,method,p=None,bit=None,questions=(0,1)):
        # Neither the prefix nor the operator has read the suffix at the write site.
        # Recompute full contexts through depth for each independent question.
        data=[]
        for q in questions:
            ids=mx.concatenate([self.notes[route],mx.array([self.suffix[q]]*len(route))],1)
            x=self.run(self.embed(ids),0,depth)
            def inject(loc,d,orig):
                old=orig[:,loc].astype(mx.float32)
                new=unit(unit(old)+d)*mx.sqrt((old*old).sum(-1,keepdims=True)+1.e-10)
                return mx.concatenate([orig[:,:loc],new[:,None].astype(orig.dtype),orig[:,loc+1:]],1)
            if method=='split':
                for j,loc in enumerate(self.slots):
                    choice=route//2 if j==0 else route%2
                    x=inject(loc,(2*choice-1)[:,None]*p[j],x)
            elif method=='summary':x=inject(self.pos,p[bit],x)
            elif method!='unchanged':raise ValueError(method)
            data.append(self.logits(self.run(x,depth,len(self.layers))))
        return mx.stack(data,1)
