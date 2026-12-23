"""Inference for named records and ordered statements. No checkpoint code or network access."""
from pathlib import Path
import json,re,time
import numpy as np
from .graph import graph,propagate,DIM
from .articles import article_matrix,predict_scores
from ..integrated.chat import chat

def vocabulary(graphs):
    return sorted({w.casefold() for g in graphs for s in g['parts'] for w in re.findall(r"\w+",s) if w[0].islower()})

def state(g,weights,known,threshold=.85,reverse=False):
    p,f,table,trace=propagate(g,weights,reverse=reverse)
    winner=int(p.argmax());score=float(p[winner])
    records={}
    for i,row in enumerate(table):
        if row.max()>.1:records[g['keys'][i]]=g['choices'][int(row.argmax())]
    focus=None
    if f.size and f[:,winner].max()>0:
        focus=g['keys'][int(np.argmax(f[:,winner]))]
    unexpected=sorted({w for w in vocabulary([g]) if w not in known and w not in {a.lower() for a in g['choices']}})
    why=None
    if not trace or not focus or focus not in records:why='no_supported_path'
    elif records[focus]!=g['choices'][winner]:why='ambiguous_binding'
    elif len(set(records.values()))!=len(records):why='conflicting_records'
    elif score<threshold:why='low_link_mass'
    elif unexpected:why='new_wording'
    return dict(candidate=g['choices'][winner] if score>0 else None,focus=focus,records=records,
                scores=p.tolist(),mass=score,unknown=unexpected,status=why or 'ready',trace=trace)

def lookup(result,choices,opposite=False):
    who=result['focus']
    records=result['records']
    if who not in records:return None
    names=sorted(records)
    if opposite:who=names[(names.index(who)+1)%len(names)]
    text='Look up the entry in the table. Reply with only the correct letter.\n'
    text+='\n'.join(a+' = '+records[a] for a in names)
    return text+'\nWhat is the entry for '+who+'?'

def choice_prompt(kind,text,choices):
    return chat(kind,text+'\n'+'\n'.join(chr(65+i)+'. '+s for i,s in enumerate(choices)))+'Answer:'

def article_prompt(engine,question,doc):
    text=doc['title']+' '+ ' '.join(doc['sentences'])
    ids=engine.encode(text)
    evidence=engine.tok.decode(ids[:120])
    return chat(engine.kind,'Give only the shortest correct name or phrase. No explanation.\n'+evidence+'\nQuestion: '+question)

class Compiler:
    """Load only local JSON profiles. Scoring links takes NumPy. Fitting also needs Torch."""
    def __init__(self,weights,known,*,threshold=.85,article=None,meta=None):
        self.weights=np.asarray(weights,float)
        if self.weights.shape!=(DIM,) or not np.isfinite(self.weights).all() or np.abs(self.weights).max()>100:raise ValueError('Invalid compiler weights')
        if not 0<=threshold<=1:raise ValueError('Threshold must be in [0,1]')
        self.threshold=threshold
        self.known=frozenset(known);self.article=article;self.meta=meta or {}
    @classmethod
    def fit(cls,rows,*,seed=123,epochs=10,lr=.025,contrast=None,threshold=.85,backend="auto"):
        """Fit from raw labeled text. Assign matching group IDs to aligned variations."""
        from .learn import train
        data=list(rows)
        if not data:raise ValueError('Supply labeled rows')
        groups=[];labels=[];graphs=[];seen={}
        for i,r in enumerate(data):
            g=graph(r['text'],r['choices']);v=r['answer']
            y=g['choices'].index(v) if isinstance(v,str) else v
            if type(y)!=int or not 0<=y<len(g['choices']):raise ValueError('Invalid answer')
            group=('g',r['group']) if 'group' in r else ('row',i)
            if seen.setdefault(group,g['choices'])!=g['choices']:raise ValueError('Choices must align within a group')
            groups.append(group);labels.append(y);graphs.append(g)
        if contrast is None:contrast=1. if len(seen)<len(data) else 0.
        w,h=train(graphs,labels,groups,seed=seed,lr=lr,epochs=epochs,strength=contrast,backend=backend)
        return cls(w,vocabulary(graphs),threshold=threshold,meta=dict(examples=len(data),seed=seed,contrast=contrast,loss=h))
    @classmethod
    def load(cls,path=None):
        p=Path(path) if path else Path(__file__).with_name('default.json')
        if p.stat().st_size>10_000_000:raise ValueError('Oversized profile')
        x=json.loads(p.read_text())
        if x.pop('schema',None)!='origami-compiler-1':raise ValueError('Unsupported profile format')
        return cls(**x)
    def save(self,path):
        with Path(path).open('x') as f:
            json.dump(dict(schema='origami-compiler-1',weights=self.weights.tolist(),known=sorted(self.known),
                      threshold=self.threshold,article=self.article,meta=self.meta),f,allow_nan=False)
    def compile(self,text,choices):
        start=time.perf_counter()
        g=graph(text,choices)
        result=state(g,self.weights,self.known,self.threshold)
        result.update(seconds=time.perf_counter()-start)
        return result
    def answer(self,text,choices,*,model=None,mode='safe'):
        """Safe abstains on unsupported text. Direct uses the LLM only on unsupported text.
        Audit runs the compact reader on all available paths, including unvalidated wording.
        """
        if mode not in ('safe','direct','audit'):raise ValueError('Expected safe, direct or audit')
        start=time.perf_counter()
        r=self.compile(text,choices);answer=None;route='abstain'
        supported=r['status']=='ready'
        if supported or mode=='audit':
            if model is None:
                if supported or mode=='audit':answer=r['candidate'];route='compiled' if answer else 'abstain'
            else:
                block=lookup(r,choices)
                if block is not None:route='lookup'
                elif mode=='audit':route='direct'
        elif mode=='direct':
            if model is None:raise ValueError('Direct fallback requires a model')
            route='direct'
        if route in ('lookup','direct'):
            if route=='direct':block='Reply with only the correct letter.\n'+text
            e=model.engine
            z,_,cost=e.scores([choice_prompt(e.kind,block,choices)])
            r['work']=cost;answer=choices[int(z[0,:len(choices)].argmax())]
        return dict(answer=answer,route=route,diagnostics=r,seconds=time.perf_counter()-start)
    def select(self,question,documents):
        if not self.article:raise ValueError('This profile has no passage ranker')
        if not isinstance(question,str) or not question.strip() or len(question)>2000:raise ValueError('Supply a short question')
        if not isinstance(documents,(tuple,list)) or len(documents)!=10:raise ValueError('Supply ten titled passages')
        for d in documents:
            if not isinstance(d,dict) or not isinstance(d.get('title'),str) or not isinstance(d.get('sentences'),list) or not d['sentences'] or not all(isinstance(s,str) and s.strip() for s in d['sentences']):raise ValueError('Expected title and list of sentences')
            if sum(map(len,d['sentences']))+len(d['title'])>24000:raise ValueError('Shorten each passage')
        a,b=article_matrix(dict(question=question,docs=documents))
        x=np.column_stack((a,b)) if self.article['extended'] else a
        z=predict_scores(x,self.article['spec'])
        return dict(index=int(z.argmax()),scores=z.tolist(),title=documents[int(z.argmax())]['title'])
    def ask(self,question,documents,*,model,max_tokens=12):
        start=time.perf_counter();r=self.select(question,documents);e=model.engine
        out=e.complete(article_prompt(e,question,documents[r['index']]),max_tokens)
        return dict(answer=out['text'],evidence=r,work=out,seconds=time.perf_counter()-start)
