"""A domain-independent sentence retriever and optional unchanged input fallback."""
import re
import numpy as np
from .induce_features import words,segments
from .induce import prepare,letters
from .reader import ids

def focus(c):
    s=c['passage'];ranges=segments(s)
    sets=[words(s[i:j]) for i,j in ranges]
    ans=[words(z) for z in c['options']]
    qw=words(c['question'])
    pool=set.union(*ans)-set.intersection(*ans)
    distinct=[a&pool for a in ans]
    eligible=[i for i,r in enumerate(sets) if all(r&d for d in distinct)]
    # A unique chain requires an option-bearing sentence and a nonconstant overlap.
    if len(eligible)<2:return c,-1
    vocab=sorted(set.union(*sets)-pool)
    if not vocab:return c,-1
    x=np.array([[w in r for w in vocab] for r in sets],float)
    x/=x.sum(0)
    seed=x@np.array([w in qw for w in vocab],float)
    adj=x@x.T;np.fill_diagonal(adj,0)
    # Normalize seed concentration and allow message passing only via
    # non-competing sentences. Shared words cannot vote for one another.
    anchors=np.zeros_like(seed)
    anchors[eligible]=1.
    upper=words(' '.join(re.findall(r"\b[A-Z]\w+",c['question']+" "+s)))
    proper=x@np.array([w in qw and w in upper for w in vocab],float)
    link=adj@(seed*(1-anchors))
    relevance=seed+proper+link/(1.e-3+np.max(link[eligible]))*2.
    subset=relevance[eligible]
    if sum(np.isclose(subset,subset.max()))!=1:return c,-1
    idx=eligible[int(np.argmax(subset))]
    i,j=ranges[idx]
    linked=[k for k in range(len(sets)) if k not in eligible and seed[k]>0 and adj[k,idx]>0]
    p=' '.join(s[ranges[k][0]:ranges[k][1]].strip() for k in [*linked,idx])
    return dict(c,passage=p),idx

def cloze(t,c):
    p=prepare(t,c)
    # Keep the evidence and question together. Predict the answer directly.
    a=ids(t,'<|startoftext|>Give the short answer from the passage.\nPassage: ')
    b=ids(t,c['passage']+'\nQuestion: '+c['question']+'\nAnswer:')
    tokens=[ids(t,' '+v.strip())[0] for v in c['options']]
    return dict(seq=a+b),tokens
