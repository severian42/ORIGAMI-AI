"""Public G45 interface. Trained auxiliary decisions stay opt-in."""
import json,time
from pathlib import Path
import numpy as np
from .induced_runtime import InducedReader
from .induce_focus import focus
from .induce_cascade import cascade
from .induce_paths import path_scores
from .induce import prepare,letters
from .receiver_lfm import generate

def validate(c):
    if not isinstance(c,dict) or not isinstance(c.get('options'),list) or len(c['options']) not in (2,3):
        raise ValueError('Supply a question, passage and two or three choices.')
    for s in [c.get('passage'),c.get('question'),*c['options']]:
        if not isinstance(s,str) or not s.strip() or '<|' in s:
            raise ValueError('Expected plain, nonempty text.')
    if len({s.strip().casefold() for s in c['options']})!=len(c['options']):
        raise ValueError('Choices must be distinct.')

def standalone(c,folder,method='paths'):
    """Zero model calls. Abstain when the features do not separate choices."""
    start=time.perf_counter()
    validate(c)
    if len(c['options'])!=2 or len(c['passage'])>1024:
        raise ValueError('The symbol reader accepts two choices and at most 1024 characters.')
    models=json.loads((Path(folder)/'paths.json').read_text())
    if method in ('convention','cascade'):
        item,pos=focus(c)
        j,k,s=cascade(item,models,'logistic' if method=='convention' else 'directed')
        return dict(index=j,answer=None if j is None else c['options'][j],method=method,
                    readout=k,scores=s,generations=0,positions=0,evidence=item['passage'],
                    selected_sentence=pos if pos>=0 else None,seconds=time.perf_counter()-start)
    if method!='paths':raise ValueError('Unknown standalone method')
    m=models['directed']
    s=path_scores(c,m)
    j=None if abs(s[0]-s[1])<1.e-10 else int(s[1]>s[0])
    return dict(index=j,answer=None if j is None else c['options'][j],method='paths',
                readout='abstain' if j is None else 'paths',scores=s,generations=0,positions=0,
                seconds=time.perf_counter()-start)

class AutonomousReceiver(InducedReader):
    def __init__(self,m,t,folder):
        super().__init__(m,t,folder)
        self.folder=folder

    def answer(self,c,method='focused'):
        start=time.perf_counter()
        validate(c)
        if method in ('paths','convention','cascade'):return standalone(c,self.folder,method)
        if method in ('cascade-lfm','convention-lfm'):
            diagnostic=standalone(c,self.folder,method[:-4])
            out=self.answer(c,'focused')
            out.update(method=method,path_scores=diagnostic['scores'])
            if diagnostic['index'] is not None:
                for k in ('index','answer','readout'):out[k]=diagnostic[k]
            out['seconds']=time.perf_counter()-start
            return out
        if method not in ('native','focused','hybrid'):return super().answer(c,method)
        item,pos=focus(c) if method=='focused' else (c,-1)
        p=prepare(self.r.t,item)
        result,_=generate(self.r,[p],1,[letters(self.r.t,len(item['options']))],False)
        z=result[0];j=int(np.argmax(z['scores']))
        out=dict(index=j,answer=c['options'][j],method=method,readout='native',raw_index=j,
                 evidence=item['passage'],selected_sentence=None if pos<0 else pos,scores=z['scores'],
                 positions=z['positions'],generations=1)
        if method=='hybrid':
            diagnostic=standalone(c,self.folder)
            out['path_scores']=diagnostic['scores']
            if diagnostic['index'] is not None:
                for k in ['index','answer','readout']:out[k]=diagnostic[k]
        out['seconds']=time.perf_counter()-start
        return out
