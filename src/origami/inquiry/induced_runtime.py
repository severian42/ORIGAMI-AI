"""Inference on one short passage, a question and two or three answer strings."""
from pathlib import Path
import json,time
import numpy as np
from .induce_focus import focus
from .induce_features import extract,stack
from .induce_views import observe
from .induce_readout import predict,make_views
from .reader import Frozen

def product_score(d,p,w):
    v=make_views(d,p)
    pooled=np.concatenate([v['z'],v['p'],v['x'].sum(2)/v['valid'].sum(1)[:,None,None]],2)
    return pooled@w['w']+((pooled@w['W'])*v['q'][:,None,:]).sum(2)

class InducedReader:
    def __init__(self,m,t,folder):
        self.r=Frozen(m,t)
        self.models=json.loads((Path(folder)/'short_models.json').read_text())
        self.par=dict(np.load(Path(folder)/'short_transform.npz'))
        self.kernel=dict(np.load(Path(folder)/'product.npz'))

    def answer(self,c,method='auto'):
        if method not in ('auto','interaction','product','attention','native','focused'):
            raise ValueError('Unknown readout')
        if not 2<=len(c['options'])<=3 or len(set(c['options']))!=len(c['options']):
            raise ValueError('Supply two or three distinct options')
        start=time.perf_counter()
        item,pos=focus(c) if method!='native' else (c,-1)
        z=observe(self.r,[item])[0]
        f=extract(self.r.t,item,z['attention'].astype('f2'),z['query'].astype('f2'),z['logits'])
        view=stack([f])
        actual=method
        if method=='auto':actual='interaction' if pos>=0 and f['shared'] else 'native'
        if actual in ('native','focused'):score=z['logits']
        elif actual=='product':score=product_score(view,self.par,self.kernel)[0]
        else:score=predict(view,self.par,self.models,'pure' if actual=='interaction' else 'copy')[0]
        winner=int(score.argmax())
        return dict(answer=c['options'][winner],index=winner,method=method,readout=actual,
                    scores=score.tolist(),raw_index=int(z['logits'].argmax()),evidence=item['passage'],
                    selected_sentence=pos if pos>=0 else None,shared_sentences=f['shared'],
                    generations=1,positions=z['positions'],seconds=time.perf_counter()-start)
