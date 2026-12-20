"""Offline experimental G44 reader. No fitting or network at deployment."""
from pathlib import Path
import time,json,re
import numpy as np
from .reader import Frozen,ids
from .receiver_lfm import generate,prompt
from .receiver_code import corrected,pack_code
from .receiver_math import math_design
from .localized import decode
from .directional import place_input,track

def forest_score(data,x):
    """Evaluate a serialized small numeric tree ensemble. No model deserialization."""
    x=np.asarray(x,'f')
    if not np.isfinite(x).all():raise ValueError('Non-finite operand features')
    score=np.full(len(x),data['offset'],float)
    for tree in data['trees']:
        t=np.asarray(tree)
        idx=np.zeros(len(x),int)
        for _ in range(len(tree)):
            v=t[idx]
            a=v[:,4]==0
            if not a.any():break
            idx[a]=np.where(x[a,v[a,0].astype(int)]<=v[a,1],v[a,2],v[a,3])
        else:raise ValueError('Non-terminating decision tree')
        score+=v[:,5]
    return score

def numeric(text):
    m=re.match(r'(?i)(?:(?:the )?(?:answer|result)(?: is)?[: ]+)?\s*\$?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d/])',text.strip().strip('`'))
    return float(m[1].replace(',','')) if m else None

class Receiver:
    def __init__(self,model,tokenizer,folder):
        self.r=Frozen(model,tokenizer)
        folder=Path(folder)
        self.settings=json.loads((folder/'local_settings.json').read_text())
        self.math=json.loads((folder/'trees.json').read_text())

    def answer(self,case,task,method='orig'):
        if task not in ('place','math','code','track'):raise ValueError('Unknown task')
        if method not in ('orig','native','pointer'):raise ValueError('Unknown decoder')
        if '<|' in json.dumps(case) or len(json.dumps(case))>6000:raise ValueError('Unsafe or long input')
        ts=time.perf_counter();r=self.r;t=r.t
        cap=dict(code=32,math=10).get(task,1)
        choices=None;detail={}
        if task=='code':z=pack_code(t,case,0)
        elif task=='math':
            if not 2<=len(re.findall(r'\d+(?:\.\d+)?',case['body']+' '+case['q']))<=5:
                raise ValueError('Math expects 2 to 5 numeric mentions')
            z=prompt(t,case,task,0)
        else:
            s=place_input(case) if task=='place' else case['problem']
            opts=[x.split(') ',1)[1] for x in s.split('Options:\n')[1].splitlines()]
            if not 2<=len(opts)<=7:raise ValueError('Expected 2 to 7 lettered options')
            choices=[[ids(t,chr(65+i))[0] for i in range(len(opts))]]
            z=prompt(t,dict(problem=s),task,0)
        if len(z['seq'])>224:raise ValueError('Prompt exceeds 224 tokens')
        if task=='code' and method!='native':
            item=corrected(r,[z],method)[0];answer=item['text']
            detail['edits']=[i for i,(a,b) in enumerate(zip(item['tokens'],item['native'])) if a!=b]
        else:
            out,h=generate(r,[z],cap,choices,method!='native')
            item=out[0];answer=item['text']
            if method!='native' and task=='math':
                nums,ix,fam,x=math_design(t,case,h[0],numeric(item['text']))
                names=['cpu','answer','pointer']+(['joint'] if method=='orig' else [])
                j=int(forest_score(self.math[method],np.hstack([x[k] for k in names])).argmax())
                answer=float(nums[j])
                detail.update(program=int(fam[j]),operands=[int(v) for v in ix[j] if v>=0],
                              raw=item['text'],candidates=len(nums))
            elif method!='native' and task in ('place','track'):
                if task=='place':
                    if not re.search(r'\b(previously hosted|now hosts)\b',case['q']):
                        raise ValueError('Expected a previously hosted or now hosts question')
                    result=decode(t,case,h[0],item['scores'],self.settings)
                    j=result['local' if method=='orig' else method]
                    detail['readout']='localized' if method=='orig' else method
                else:
                    result=track(t,s,h[0],item['scores'])
                    j=result[method]
                    detail['complete_graph']=bool(result['coverage'])
                answer=chr(65+j);detail.update(value=opts[j],raw=item['text'])
        return dict(answer=answer,task=task,method=method,details=detail,
                    generations=1,positions=item['positions'],steps=cap,
                    seconds=time.perf_counter()-ts)
