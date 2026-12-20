"""Local in-memory G40 reader. See README for the source-format contract."""
import time
import numpy as np
from .reader import Frozen, pack, proposals, LIMIT, STEPS
from .search import pair
from .verify import probes, force, effects
from .policy import response, recipes


def retrieve(case,weights,search='base'):
    if not isinstance(case.get('question'),str) or not case['question'].strip():
        raise ValueError('A nonempty question is required.')
    for doc in case.get('docs',[]):
        if not isinstance(doc.get('title'),str) or not isinstance(doc.get('sentences'),list) or not doc['sentences']:
            raise ValueError('Each passage needs a title and a sentence list.')
        if not all(isinstance(v,str) for v in doc['sentences']):
            raise ValueError('Sentences must be strings.')
    if search not in ('base','orig','doc','bm','graph'):
        raise ValueError('Unknown retrieval setting')
    return pair(case,weights[search])


class FrozenInquiry:
    """Answers are model proposals. Source positions indicate retrieval, never proof."""
    def __init__(self,model,tokenizer,weights,policies):
        self.reader=Frozen(model,tokenizer)
        self.weights=weights
        self.policies=policies

    def answer(self,case,search='base',policy='standard'):
        if policy not in ('forward','standard','mixed'):
            raise ValueError('Use forward, standard or mixed')
        start=time.perf_counter()
        r=self.reader
        indexes=retrieve(case,self.weights,search)
        cols=pack(r.t,case,indexes)
        prompts=proposals(r.t,case,indexes,cols)
        if policy=='forward':
            prompts=prompts[:1]
        issued=time.perf_counter()
        words,probs,_=r.generate(prompts)
        answers=[r.result(y,p) for y,p in zip(words,probs)]
        gen=time.perf_counter()
        chosen=0
        assessment=[]
        checks=0
        measured=0
        if len({tuple(a['tokens']) for a in answers})>1:
            item=dict(answers=answers,pair=indexes)
            values=probes(r.t,case,item)
            keys=[(tuple(x),tuple(y)) for x,y in values]
            unique=list(dict.fromkeys(keys))
            batch=[(list(x),list(y)) for x,y in unique]
            scores,measured=force(r,batch)
            checks=len(batch)
            lookup=dict(zip(unique,scores))
            obs=[[lookup[z] for z in keys[i:i+5]] for i in range(0,len(keys),5)]
            vec=response(case,item,dict(obs=obs))
            chosen=int(recipes(vec,self.policies)[policy])
            assessment=[effects(z) for z in obs]
        done=time.perf_counter()
        return dict(answer=answers[chosen]['answer'],terminated=answers[chosen]['ended'],
            selected=int(chosen),candidates=[z['answer'] for z in answers],
            sources=[dict(index=i,title=case['docs'][i]['title'],sentence_indices=v[1]) for i,v in zip(indexes,cols)],
            measurements=assessment,probe_sequences=checks,positions=len(prompts)*(LIMIT+STEPS-1)+measured,
            seconds=dict(prepare=issued-start,generate=gen-issued,verify=done-gen,total=done-start))
