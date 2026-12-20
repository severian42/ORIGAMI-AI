"""Common MLX token intervention. The pilot has no access to option text."""
import numpy as np
from . import distributed_synthesis as ds
from .semantic_memory import _ids,_check

class FrozenWrite:
    def __init__(self,model,t,kind,learn):
        import mlx.core as mx
        self.model,self.t,self.kind=model,t,kind
        self.params={k[9:]:mx.array(v) for k,v in learn.items() if k.startswith('standard_')}
        self.lead=_ids(t,('<|begin_of_text|>' if kind=='smol' else '<|startoftext|>')+'<|im_start|>user\nMatch the intent of this customer message:')
        assert len(self.lead)==12
        self.norm=model.model.norm if kind=='smol' else model.model.embedding_norm
        self.embed=model.model.embed_tokens

    def field(self,ids,lens,z,idx):
        import mlx.core as mx
        L=lens[np.arange(len(ids)),idx]
        b=dict(n=len(ids),ids=mx.array(ids),length=mx.array(lens),L=mx.array(L),top=mx.array(idx),score=mx.array(((z-z.max(1,keepdims=True))/.24).astype('f')))
        aligned,ref,features=ds.kernel(self.model,b)
        e,w,g=ds.mix(b,(aligned,ref,features),self.params,'standard')
        E=self.embed(b['ids']).astype(mx.float32)
        valid=mx.arange(14)[None,None,:]<b['length'][:,:,None]
        means=ds.unit((E*valid[...,None]).sum(2))
        mx.eval(means,e,w,g)
        return (e,w,g,means)

    def forward(self,x,L,field,gain,stop=None):
        import mlx.core as mx
        n,width=x.shape[:2]
        e,w,g,_=field
        mask=mx.arange(width)[:,None]>=mx.arange(width)[None,:]
        live=mx.arange(width)[None,:]<L[:,None]+12
        scale=mx.array(np.asarray(gain,dtype='f').reshape(-1,1,1))
        trace=[]
        for j,layer in enumerate(self.model.layers):
            if j in (0,3,7):
                old=x[:,12:26].astype(mx.float32)
                norm=mx.sqrt((old*old).sum(-1,keepdims=True)+1e-10)
                step=scale*g[(0,3,7).index(j)]
                v=ds.unit(old/norm+step*e)*norm
                v=mx.where(live[:,12:26,None]&(scale!=0),v.astype(x.dtype),x[:,12:26])
                x=mx.concatenate([x[:,:12],v,x[:,26:]],1)
            if self.kind=='smol':x=layer(x,"causal")
            else:x=layer(x,"causal" if layer.is_attention_layer else None)
            if stop and j in (0,3,7):
                h=x[:,12:26].astype(mx.float32)
                trace.append((h*live[:,12:26,None]).sum(1)/L[:,None])
                if j+1==stop:return mx.stack(trace,1)
        return x

    def pilot(self,ids,lens,idx,field,gain):
        import mlx.core as mx
        rows=np.arange(len(idx));L=mx.array(lens[rows,idx])
        token=mx.array(np.column_stack([np.tile(self.lead,(len(ids),1)),ids[rows,idx]]))
        x=self.embed(token)
        h=mx.stack([self.forward(x,L,field,v,8) for v in [0.,gain]],1)
        e,w,g,means=field
        mx.eval(h)
        return dict(h=np.asarray(h).copy(),means=np.asarray(means).copy(),weight=np.asarray(w).copy(),length=np.asarray(L).copy())

    def encode_choice(self,opts,code):
        ss='Choose the new message matching the requested intent.'
        for c,item in zip(('ABC','123')[code],opts):ss+='\n('+c+') '+_check(item)
        ss+='\nReply with just the '+('letter','number')[code]+'.<|im_end|>\n<|im_start|>assistant\n'
        ss+=('<think>\n\n</think>\n' if self.kind=='smol' else '<think></think>\n')+'Answer: ('
        return _ids(self.t,ss)

    def answer(self,ids,lens,idx,field,gain,O,check=False):
        import mlx.core as mx
        rows=np.arange(len(ids));L=lens[rows,idx]
        result=[];padded=real=0
        for c in [0,1]:
            suffix=[self.encode_choice(o[c],c) for o in O]
            seq=[self.lead+ids[i,j,:l].tolist()+_ids(self.t,'\n')+v for i,(j,l,v) in enumerate(zip(idx,L,suffix))]
            width=27+max(map(len,suffix));padded+=width*len(ids);real+=sum(map(len,seq))
            token=mx.array([v+[0]*(width-len(v)) for v in seq])
            x=self.forward(self.embed(token),mx.array(L),field,gain)
            pos=mx.array([len(v)-1 for v in seq])
            code=[_ids(self.t,a) for a in ('ABC','123')[c]]
            assert all(len(v)==1 for v in code)
            codes=mx.array([v[0] for v in code])
            logits=self.embed.as_linear(self.norm(x[mx.arange(len(ids)),pos]))[:,codes].astype(mx.float32)
            mx.eval(logits)
            if check:
                native=self.model.model(token)
                hdiff=mx.max(mx.abs(self.norm(x)-native)).item()
                aligned=self.embed.as_linear(native[mx.arange(len(ids)),pos])[:,codes]
                print('native hidden + last projection diffs',hdiff,mx.max(mx.abs(aligned-logits)).item())
                assert hdiff==0 and mx.max(mx.abs(aligned-logits)).item()==0
                ref=self.model(token)[mx.arange(len(ids)),pos][:,codes].astype(mx.float32)
                print('native diff',self.kind,c,mx.max(mx.abs(logits-ref)).item())
                assert mx.max(mx.abs(logits-ref)).item()<=.25 and np.array_equal(np.asarray(logits).argmax(1),np.asarray(ref).argmax(1))
            result.append(np.asarray(logits).copy())
        z=np.stack(result,1)
        assert np.isfinite(z).all()
        return z,padded,real
