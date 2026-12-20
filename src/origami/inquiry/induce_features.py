"""Generic punctuation, word alignment and attention statistics. No relation grammar."""
import re
import numpy as np
from .induce import prepare

def center(a,axis=0):
    return a-a.mean(axis=axis,keepdims=True)

def segments(s):
    return [(m.start(),m.end()) for m in re.finditer(r'[^.!?;\n]+[.!?;]*',s) if m.group().strip()] or [(0,len(s))]

def words(s):
    return {z.casefold() for z in re.findall(r'\w+',s)}

def extract(t,c,attention,query,logits):
    p=prepare(t,c)
    s,q,*options=p['parts']
    n=len(options)
    ranges=segments(s)
    off=p['offsets'][0]
    a,b=p['spans'][0]
    assert attention.shape[1]==len(p['seq'])
    # Word overlap only grounds literal mentions. Words in all options cancel.
    opts=list(map(words,options))
    mask=np.zeros((len(ranges),len(off)))
    occ=np.zeros((n,len(off)))
    for j,(l,h) in enumerate(ranges):
        mask[j]=[float(l<y and x<h) for x,y in off]
    for m in re.finditer(r'\w+',s):
        v=np.array([m[0].casefold() in z for z in opts])
        if not v.any() or v.all():continue
        ix=[j for j,(x,y) in enumerate(off) if x<m.end() and m.start()<y]
        occ[:,ix]+=v[:,None]/max(1,len(ix))
    # Rows give view by time by head, with the full-prompt answer row last.
    att=attention.astype('f')
    f=att[[0,1,-2],a:b].transpose(1,0,2).reshape(b-a,-1)
    assert np.isfinite(f).all()
    sets=[words(s[l:h]) for l,h in ranges]
    qw=words(q)
    vocab=sorted(set.union(*sets))
    incidence=np.array([[w in r for w in vocab] for r in sets],float)
    incidence/=np.maximum(1,incidence.sum(0))**.75
    link=incidence@incidence.T
    np.fill_diagonal(link,0)
    link=link/np.maximum(link.sum(1,keepdims=True),1e-8)
    seed=incidence@np.array([w in qw for w in vocab],float)
    lex=np.stack([seed,link@seed,link@link@seed],axis=1)
    # Candidate effects, record effects, and paired evidence in each record.
    mass=mask@f
    match=occ[:,None,:]*mask[None,:,:]
    count=match.sum(2)
    raw=match@f
    positive=(count>0).all(0)
    shared=positive.sum()
    # A missing option in a sentence is evidence of absence, not infinite odds.
    scaled=raw/(mass[None,:,:]+1e-8)
    loc=center(np.log1p(50*scaled),0)
    countdelta=center(np.log1p(count),0)
    loc=np.concatenate([loc,countdelta[:,:,None]],axis=-1)
    # Keep context-only fragments from acting as invented zero-contrast records.
    relevance=np.c_[np.log(1e-7+mass),lex]
    usable=(count>0).any(0)
    if not usable.any():usable[:]=True
    rel=center(relevance[usable],0)
    loc=loc[:,usable]
    opmass=np.array([att[-1,l:h].sum(0) for l,h in p['spans'][2:]])
    pointer=center(np.c_[np.log1p(100*(occ@f)),np.log(1e-7+opmass)],0)
    native=center(np.asarray(logits).reshape(n,1),0)
    lexical=center(np.array([[len(z&qw),len(z),len(z&words(s))] for z in opts],float))
    # A question vector shared by options, read strictly before any option.
    query=query.astype(float)
    query=query/np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-8)
    return dict(x=loc.astype('f'),r=rel.astype('f'),p=pointer.astype('f'),z=native.astype('f'),
                lex=lexical.astype('f'),q=query.flatten().astype('f'),shared=int(shared),
                positions=np.flatnonzero(usable),ranges=ranges)

def stack(fs):
    size=max(len(z['r']) for z in fs)
    pad=lambda x:np.pad(x,[(0,0)]*(x.ndim-2)+[(0,size-x.shape[-2]),(0,0)])
    return {k:np.stack([pad(z[k]) if k in ('r','x') else z[k] for z in fs])
            for k in ('p','z','x','r','lex','q','shared')}|{'valid':np.arange(size)[None,:]<np.array([len(z['r']) for z in fs])[:,None]}
