"""Opt-in, checkpoint-specific LFM3 next-token runtime. No training or scoring dependencies."""
import numpy as np
from .frozen import chain_views, news_views, intervene, facts, render
from .frozen_memory import select_rows

class FrozenLFM:
    """Takes an already-loaded local LFM3 model and its tokenizers.Tokenizer."""
    def __init__(self, model, tokenizer):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models.base import create_attention_mask
        if tree_flatten(model.trainable_parameters()) or model.training:
            raise ValueError('Call model.freeze() and model.eval() before use')
        if len(model.layers)!=24 or not model.config.tie_word_embeddings:
            raise ValueError('Expected 24-block tied LFM3')
        self.model=model
        self.tok=tokenizer
        self.mx=mx
        self.mask=create_attention_mask
        if tokenizer.token_to_id('<|startoftext|>')!=124894:
            raise ValueError('Unexpected tokenizer')

    def encode(self,text):
        return self.tok.encode(text,add_special_tokens=False).ids

    def pack(self, groups):
        encoded=[[[124894]+self.encode(s) for s in views] for views in groups]
        lens=np.array([[len(a) for a in b] for b in encoded],np.int32)
        size=int(lens.max())
        if len(groups)*len(groups[0])*size>16384:
            raise ValueError('Split batch to stay within this experimental prefill budget')
        x=np.zeros((*lens.shape,size),np.int32)
        for i,ex in enumerate(encoded):
            for j,ids in enumerate(ex):
                x[i,j,:len(ids)]=ids
        return x,lens

    def _layers(self,h,start,stop):
        for layer in self.model.layers[start:stop]:
            mask=None
            if layer.is_attention_layer:
                window=self.model.config.sliding_window if layer.layer_type=='sliding_attention' else None
                mask=self.mask(h,None,window_size=window)
            h=layer(h,mask)
        return h

    def _head(self,z):
        return self.model.model.embed_tokens.as_linear(z).astype(self.mx.float32)

    def predict_ids(self,x,n,domain,mode='plain'):
        """Return vocabulary IDs. x[B,4,L] is factual, neutral query, foil, both."""
        mx=self.mx
        if domain not in ('news','chain') or mode not in ('plain','orig','conventional','logit','noop','rotate'):
            raise ValueError('Unsupported domain or method')
        b,k,length=x.shape
        if k!=4 or n.shape!=(b,k) or n.min()<1 or n.max()>length:
            raise ValueError('Invalid view shapes')
        if mode=='plain':use=1
        elif mode=='conventional' and domain=='news':use=2
        else:use=4
        ids=mx.array(x[:,:use].reshape(-1,length))
        pos=mx.array(n[:,:use].reshape(-1)-1)
        rows=mx.arange(b*use)
        if mode in ('orig','noop','rotate'):
            layer=23 if domain=='chain' else 18
            h=self._layers(self.model.model.embed_tokens(ids),0,layer)
            v=h[rows,pos].reshape(b,k,-1).astype(mx.float32)
            new=intervene(v,'rotate' if mode=='rotate' else 'joint',float(mode!='noop'),mx)
            ref=h[::k]
            target=pos[::k]
            ref[mx.arange(b),target]=new.astype(ref.dtype)
            if layer==23 and np.all(n[:,0]==length):
                ref=ref[:,-self.model.config.conv_L_cache:]
                target=mx.full((b,),ref.shape[1]-1,dtype=mx.int32)
            z=self._layers(ref,layer,24)[mx.arange(b),target]
            out=self._head(self.model.model.embedding_norm(z))
        else:
            z=self._head(self.model.model(ids)[rows,pos]).reshape(b,use,-1)
            if use==1:out=z[:,0]
            elif use==2:out=z[:,0]-.25*z[:,1]
            else:out=intervene(z,'joint',.5 if domain=='chain' else .25,mx)
        return out.argmax(1)

    def answer(self,reading,domain,mode='plain'):
        x,n=self.pack([reading.cross()])
        answer=int(self.predict_ids(x,n,domain,mode).item())
        return self.tok.decode([answer])

    def chain(self,text,mode='plain',history=False):
        if history:
            rows,q=facts(text)
            selected=select_rows(rows,q,'graph')
            text=render([rows[j] for j in selected],q)
        return self.answer(chain_views(text)[0],'chain',mode)

    def news(self,summary,prefix,mode='plain'):
        ids=self.encode(prefix)
        if not ids:raise ValueError('A headline prefix is required')
        return self.answer(news_views(summary,prefix,self.tok.decode(ids[-1:])),'news',mode)
