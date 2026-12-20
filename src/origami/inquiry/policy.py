"""Select among free-form answers. All inputs are available at inference."""
from itertools import product
import re,string
import numpy as np
from .verify import effects

def clean(text):
    return ' '.join(text.lower().translate(str.maketrans('','',string.punctuation)).split())

def response(case,item,probe):
    """The same ordered candidates and evidence measurements for every policy."""
    answers=item['answers']
    quote=[' '+clean(case['docs'][d]['title']+' '+' '.join(case['docs'][d]['sentences']))+' ' for d in item['pair']]
    texts=[clean(z['answer']) for z in answers]
    flags=[]
    for j,x in enumerate(answers):
        v=texts[j]
        present=float(bool(v) and (v in ('yes','no') or any(' '+v+' ' in d for d in quote)))
        source=float(np.mean(x['logp']))
        ended=float(x['ended'])
        votes=texts.count(v)-1
        # Unanimous answers bypass probing in normal use.
        if not probe['obs']:
            flags.append([source,ended,present,votes,source,source,0.,0.,0.,0.,0.,0.,0.])
            continue
        e=effects(probe['obs'][j])
        a,b=e['first'],e['second']
        flags.append([source,ended,present,votes,e['full'],e['robust'],
                      np.tanh(e['context']),np.tanh(e['weakest']),np.tanh(e['joint']),
                      np.tanh(e['full']-(a+b)/2),np.tanh(e['forward']-a-b+e['empty']),
                      np.tanh(e['reverse']-a-b+e['empty']),np.tanh(e['full']-min(a,b))])
    return np.array(flags)

def grids():
    # Shared score followed by one of four residual terms per family.
    base=[]
    for measure,prior,agree,copy in product([0,4,5],[0.,.2],[0.,.35],[0.,.4]):
        w=np.zeros(13);w[measure]=1
        w[1:4]=[.4,copy,agree];w[6]=prior
        base.append(w)
    conventional=[];orig=[]
    for w in base:
        for k,gain in [(7,.5),(7,1.5),(9,.5),(12,.5)]:
            s=w.copy();s[k]+=gain;conventional.append(s)
        for gain in [.25,.5,1.,2.]:
            s=w.copy();s[8]=gain;orig.append(s)
    return {'standard':base+conventional,'mixed':orig}

def pick(f,w):
    return (f@np.asarray(w)).argmax(-1)

def recipes(f,settings):
    s=np.array(settings['mixed'])
    ablated=s.copy();ablated[8]=0
    mixed=f.copy()
    mixed[...,8]=np.roll(f[...,8],1,axis=-1)
    # Keep the joint coefficient, but attach it to the next candidate in sequence.
    choices={k:pick(f,w) for k,w in settings.items()}
    choices.update(forward=np.zeros(f.shape[:-2],int),reverse=np.ones(f.shape[:-2],int),
                   focus=np.full(f.shape[:-2],2,int),ablate=pick(f,ablated),
                   sham=pick(mixed,s),majority=f[...,3].argmax(-1),
                   confidence=f[...,0].argmax(-1),pool=f[...,4].argmax(-1))
    return choices
