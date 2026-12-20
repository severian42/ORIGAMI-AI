"""Reusable query-independent memory banks for four-color directed maps."""
import json
import numpy as np
from pathlib import Path
from .compositional import COLORS,validate
from .compositional_mlx import Memory,unit,mx

class ChainReader:
    def __init__(self,model,t,kind,store):
        self.engine=Memory(model,t,kind)
        self.kind=kind
        z=dict(np.load(Path(store)/(kind+'_release.npz')))
        self.params={k:mx.array(v) for k,v in z.items()}

    def batch(self,cards,query,*,method='rival',feedback='token',cached=False):
        if method not in ('orig','ce','bidir','rival'):raise ValueError(method)
        if feedback not in ('token','hidden','restricted'):raise ValueError(feedback)
        e=self.engine
        p=self.params[method]
        rule=mx.array(cards)
        state=mx.array(query)
        logits=[];ids=[];valid=[];latent=[]
        alive=mx.ones((len(cards),),dtype=mx.bool_)
        for j in range(cards.shape[1]):
            z,h=e.forward(p,rule[:,j],state,cache=cached)
            top=mx.argmax(z,axis=1)
            ok=(top[:,None]==e.codes).any(axis=1)
            raw=z[:,e.codes]
            pred=mx.argmax(raw,axis=1)
            logits.append(raw);ids.append(top)
            if feedback=='token':
                alive=alive & ok
                state=pred
            elif feedback=='restricted':state=pred
            else:
                # No discrete intermediate response enters the next memory.
                state=unit(h-self.params[method+'_mu'])@self.params[method+'_W']+.25
                latent.append(state)
            valid.append(alive)
        out=dict(scores=mx.stack(logits,1),ids=mx.stack(ids,1),valid=mx.stack(valid,1))
        if latent:out['continuous']=mx.stack(latent,1)
        mx.eval(*out.values())
        return {k:np.asarray(a).copy() for k,a in out.items()}

    def follow(self,cards,start,*,method='rival',feedback='token'):
        if start not in COLORS:raise ValueError(COLORS)
        rules=[validate(row) for row in cards]
        if not rules:raise ValueError('Need at least one rule')
        a=self.batch(np.asarray([rules],dtype=np.int32),np.array([COLORS.index(start)]),method=method,feedback=feedback)
        words=[self.engine.tokenizer.decode([int(i)]) for i in a['ids'][0]]
        trace=[COLORS[int(np.argmax(s))] for s in a['scores'][0]]
        if feedback=='token' and not a['valid'][0,-1]:return dict(answer=None,greedy=words,valid=False)
        if feedback=='hidden' and words[-1].strip() not in COLORS:return dict(answer=None,greedy=words,valid=False)
        return dict(answer=trace[-1],greedy=words,trace=trace,valid=True)
