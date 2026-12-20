"""Run a single frozen LFM3 choice, with an optional causal attention intervention."""
from pathlib import Path
import time,json
import numpy as np
from .reader import Frozen,ids
from .receiver_lfm import USER,A,generate
from .induce import letters
from .intrinsic import encode,prepare,finish,signals,measure
from .intrinsic_route import affinities,weighted_masks

class IntrinsicReader:
    methods=('native','short','neutral','orig','ordinary','shared','text','label','shift','blind','one','deep')
    def __init__(self,m,t,path):
        self.r=Frozen(m,t)
        folder=Path(path)
        self.center=np.load(folder/'center.npy',allow_pickle=False)
        for key in ('settings','models','picks','blind'):
            setattr(self,key,json.loads((folder/(key+'.json')).read_text()))

    def answer(self,c,method='native',task='intent'):
        return self.batch([c],method,task)[0]

    def batch(self,cases,method='native',task='intent'):
        if method not in self.methods or task not in ('intent','emotion'):raise ValueError('Unknown method or task')
        if not 1<=len(cases)<=24:raise ValueError('Expected 1 to 24 cases')
        start=time.perf_counter();r=self.r
        if any(not isinstance(c,dict) or not isinstance(c.get('items'),list) for c in cases):
            raise ValueError('Supply an items list.')
        batch=[encode(r.t,c,task) for c in cases]
        v=None;site='none';gain=0;route_seconds=0
        if method in ('native','short'):
            if method=='short':
                batch=[]
                for c in cases:
                    a,b,*_,x=c['items']
                    trait='topic or intent' if task=='intent' else 'expressed emotion'
                    prompt=USER+'Which option is most similar in '+trait+' to the target? Choose only A or B.\nTarget: '+x+'\n(A) '+a+'\n(B) '+b+A+['Answer: (','Answer:','The best match is ('][self.settings['short']]
                    batch.append(dict(seq=ids(r.t,prompt)))
            out,_=generate(r,batch,1,[letters(r.t,2)]*len(batch),False)
            z=np.array([x['scores'] for x in out])
        else:
            p=prepare(r,batch)
            tick=time.perf_counter()
            X=measure(p['raw'],self.center)
            if method=='blind':
                a=affinities(X,self.models['orig_loop']['spec'])
                p=weighted_masks(r,p,batch,a)
                config=self.blind['blind2']['spec'];strength=np.ones(len(cases))
            else:
                key=self.picks.get(method,method if method in ('one','deep') else 'orig_loop')
                route=method+'_all' if method in self.picks else 'orig_'+method if method in ('text','shift','label') else 'orig_all'
                config=self.settings[route]
                strength=signals(X,self.models,[key])[key]
                if method=='neutral':strength=np.zeros_like(strength)
                else:v=strength
            site=config['site'] if method!='blind' else 'neighbors'
            gain=config['gain']
            route_seconds=time.perf_counter()-tick
            z=finish(r,p,[dict(config,signal=strength)])[0]
        if not np.isfinite(z).all():raise ValueError('Nonfinite logits')
        elapsed=time.perf_counter()-start
        return [dict(answer='AB'[int(s.argmax())],index=int(s.argmax()),logits=s.tolist(),
           cue=None if v is None else float(v[i]),site=site,gain=gain,method=method,task=task,
           generations=1,positions=max(len(j['seq']) for j in batch),batch_size=len(cases),
           batch_seconds=elapsed,route_seconds=route_seconds) for i,s in enumerate(z)]
