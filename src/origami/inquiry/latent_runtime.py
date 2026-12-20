"""Frozen one-prefill matching. Optional recurrence is confined to the external graph."""
from pathlib import Path
import json,time
import numpy as np
from .reader import Frozen
from .latent_observe import encode,record
from .latent_graph import channels
from .latent_decide import run_model

class LatentReceiver:
    methods={'loop':'quot_loop','summary':'quot_summary','exact':'quot_exact',
             'direct':'combined_direct','native':'native','context':'hidden_loop',
             'two':'combined_loop','input':'emb_loop','attention':'attention_loop'}

    def __init__(self,model,tokenizer,folder):
        self.reader=Frozen(model,tokenizer)
        self.center=np.load(Path(folder)/'center.npy',allow_pickle=False)
        self.models=json.loads((Path(folder)/'all_models.json').read_text())

    def answer(self,case,method='summary'):
        return self.batch([case],method)[0]

    def batch(self,cases,method='summary'):
        if method not in self.methods:raise ValueError('Unknown receiver')
        if not 1<=len(cases)<=24:raise ValueError('Use batches of 1 to 24')
        spec=self.models[self.methods[method]]['spec']
        start=time.perf_counter()
        inputs=[encode(self.reader.t,c) for c in cases]
        raw=record(self.reader,inputs,taps=method!='native')
        sampled=time.perf_counter()
        features=channels(raw,self.center) if method!='native' else {}
        trace=spec['mode']=='loop'
        score=run_model(spec,features,raw,trace=trace)
        if not trace:score=score[:,None]
        if not np.isfinite(score).all():raise ValueError('Nonfinite scores')
        end=time.perf_counter()
        return [dict(answer='AB'[int(s[-1]>0)],index=int(s[-1]>0),method=method,
                     native='AB'[int(z[1]>z[0])],margin=float(s[-1]),round_margins=s.tolist() if trace else [],
                     changed_across_rounds=bool(np.any((s>0)!=(s[-1]>0))),
                     generations=1,positions=max(len(q['seq']) for q in inputs),
                     batch_size=len(cases),batch_seconds=end-start,readout_seconds=end-sampled)
                for s,z in zip(score,raw['z'])]
