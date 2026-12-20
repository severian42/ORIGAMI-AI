"""Frozen relational inference. Pure view construction and backend-agnostic state edits."""
from dataclasses import dataclass
import re
from collections import Counter

@dataclass(frozen=True)
class Reading:
    evidence: str
    query: str
    alternate_evidence: str
    alternate_query: str

    def cross(self):
        """Factual, query neutralized, evidence changed, both changed."""
        return (self.evidence + self.query, self.evidence + self.alternate_query,
                self.alternate_evidence + self.query,
                self.alternate_evidence + self.alternate_query)


def facts(text):
    """Parse the experimental assignment grammar. Keep statement order."""
    rows = text.strip().split('. ')
    q = rows.pop().split()
    if len(q) != 2 or q[1] not in ('likes','chose') or not rows:
        raise ValueError('expected an unfinished color question')
    links = 'copies' if q[1]=='likes' else 'copied'
    table=[]
    for row in rows:
        words=row.split()
        if len(words)!=3 or words[1] not in (links,q[1]):
            raise ValueError('expected assignment statements')
        table.append(tuple(words))
    return table, tuple(q)


def render(rows,q):
    return ''.join(' '+' '.join(t)+'.' for t in rows)+' '+' '.join(q)


def chain_views(text):
    """Counterfactual cyclic label permutation and a neutral question, generated locally."""
    rows,q=facts(text)
    values=sorted({v for _,r,v in rows if r==q[1]})
    if len(values)<2:
        raise ValueError('need distinct assigned values')
    lut=dict(zip(values,values[1:]+values[:1]))
    alt=[(n,r,lut[v] if r==q[1] else v) for n,r,v in rows]
    query=' '+' '.join(q)
    ev=render(rows,q)[:-len(query)]
    aev=render(alt,q)[:-len(query)]
    return Reading(ev,query,aev,' Someone '+q[1]),lut


def news_views(summary,prefix,last):
    """Same query ending with earlier headline tokens removed."""
    return Reading(' Article:'+summary,'\nHeadline:'+prefix,
                   ' Article:','\nHeadline:'+last)


def components(h):
    """Arrays indexed [batch, view, ...]. Return main effects and joint effect."""
    a,b,c,d=(h[:,j] for j in range(4))
    return ((a-b+c-d)*.25, (a+b-c-d)*.25, (a-b-c+d)*.25)


def intervene(h,mode,gain,xp):
    """Only the factual branch is changed. xp is numpy or mlx.core."""
    a,b,c,d=(h[:,j] for j in range(4))
    q,e,m=components(h)
    if mode=='joint': change=m
    elif mode=='bounded':
        size=lambda v:xp.sqrt(xp.sum(v*v,axis=-1,keepdims=True)+1.e-12)
        # Suppress very large interaction residuals and preserve original RMS.
        z=a+gain*m*xp.minimum(1.,.20*size(a)/size(m))
        return z*(size(a)/size(z))
    elif mode=='rotate':
        n=m.shape[-1]//2
        change=xp.concatenate([m[...,n:],m[...,:n]],axis=-1)
    elif mode=='add': change=q+e
    elif mode=='query': change=a-b
    elif mode=='context': change=a-c
    elif mode=='broken': change=(a-b-c+c)*.25
    elif mode=='scale': change=a
    elif mode=='other': change=e
    else: raise ValueError(mode)
    return a+gain*change


def resolve(rows,q):
    """Explicit executable baseline for finite assignment records with last-write semantics."""
    last={a:(r,b) for a,r,b in rows}
    name,terminal=q
    seen=set()
    while name not in seen:
        seen.add(name)
        rel,name=last[name]
        if rel==terminal:return name
    raise ValueError('cycle')
