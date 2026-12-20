"""Text only. No event vocabulary, template matching or task metadata."""
import hashlib,re
from collections import Counter
from functools import lru_cache
import numpy as np

DIM=4096
@lru_cache(16384)
def index(feature):
    return int.from_bytes(hashlib.blake2s(feature.encode(),digest_size=4).digest(),'little')%DIM

def check(text,choices):
    if not isinstance(text,str) or not text.strip() or len(text)>12000:
        raise ValueError('Expected 1–12000 characters')
    if not isinstance(choices,(list,tuple)) or not 2<=len(choices)<=8 or not all(isinstance(v,str) and v.strip() and len(v)<=160 for v in choices):
        raise ValueError('Supply 2–8 short, distinct answer strings')
    if len(set(v.strip().casefold() for v in choices))!=len(choices):raise ValueError('Duplicate choice')
    if any('<|' in v or '|>' in v for v in [text,*choices]):raise ValueError('Reserved chat delimiters')

def graph(text,choices):
    check(text,choices)
    opts=[v.strip() for v in choices]
    option={s.casefold():i for i,s in enumerate(opts)}
    pattern=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in sorted(opts,key=len,reverse=True))+r')(?!\w)|[\w’\x27-]+',re.I)
    parts=[s.strip() for s in re.split(r'[,;:.!?\n]+',text) if s.strip()]
    tokens=[pattern.findall(s) for s in parts]
    counts=Counter(w.casefold() for row in tokens for w in row)
    names={}
    for row in tokens:
        for w in row:
            t=w.casefold()
            if t not in option and w[0].isupper() and counts[t]>1:names.setdefault(t,w)
    if len(parts)>96 or len(names)>48:raise ValueError('Shortlist a smaller input before compiling')
    keys=list(names.values())+opts+['<query>']
    m=len(names);q=len(keys)-1
    mapping={k:j for j,k in enumerate(names)}
    mapping.update({k:m+j for k,j in option.items()})
    segments=[]
    for ix,row in enumerate(tokens):
        ids=[mapping.get(w.casefold(),-1) for w in row]
        if ix==len(tokens)-1:row=row+[''];ids=ids+[q]
        nodes=[(i,j) for i,j in enumerate(ids) if j>=0]
        if len(nodes)>16:raise ValueError('Too many candidate mentions in one clause')
        edges=[]
        for i,a in nodes:
            if m<=a<q:continue
            for j,b in nodes:
                if a==b or b==q:continue
                # Delexicalize entity labels. Source, destination, other node and context.
                tags=['@' if k==i else '#' if k==j else '*' if t>=0 else w.casefold() for k,(t,w) in enumerate(zip(ids,row))]
                role='Q' if a==q else 'V' if b>=m else 'N'
                order='+' if i<j else '-'
                feats=['bias',role,role+order,role+order+str(min(5,abs(i-j))),role+str(min(len(nodes),5))]
                for size in (1,2,3):
                    feats+=[' '.join(tags[t:t+size]) for t in range(len(tags)-size+1)]
                feats+=[role+order+' '+w for w in tags if w not in ('@','#','*')]
                edges.append((a,b,[index(v) for v in feats]))
        if edges:segments.append((ix,edges))
    return dict(keys=keys,choices=opts,segments=segments,parts=parts,m=m,query=q)

def pack(graphs):
    n=max(len(g['keys']) for g in graphs)
    steps=max([1]+[len(g['segments']) for g in graphs])
    k=max(len(g['choices']) for g in graphs)
    # Sources and destinations form a sparse local graph.
    fi=[];offset=[];where=[]
    for batch,g in enumerate(graphs):
        for s,(_,edges) in enumerate(reversed(g['segments'])):
            for u,v,f in edges:
                offset.append(len(fi));fi.extend(f);where.append((batch,s,u,v))
    end=np.array([g['query'] for g in graphs])
    target=np.array([[g['m']+i if i<len(g['choices']) else n for i in range(k)] for g in graphs])
    return n,steps,np.asarray(fi,dtype=np.int64),np.asarray(offset,dtype=np.int64),np.array(where,dtype=np.int64).reshape(-1,4),end,target

def propagate(g,weights,reverse=False):
    """Accumulate the probability flowing through the final connection to each possible value."""
    m=g['m'];q=g['query'];p=np.eye(q+1)[q]
    flow=np.zeros((m,len(g['choices'])))
    local=np.zeros_like(flow)
    steps=list(reversed(g['segments']))
    if reverse:steps=steps[:1]+steps[1:][::-1]
    trace=[]
    for ix,edges in steps:
        z=np.full((q+1,q+1),-np.inf);np.fill_diagonal(z,0)
        for a,b,f in edges:
            z[a,b]=np.logaddexp(z[a,b],float(weights[f].sum()))
        w=np.exp(z-z.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
        value=w[:m,m:q]
        flow+=p[:m,None]*value
        local=np.maximum(local,value)
        before=p.copy();p=p@w
        if np.abs(p-before).sum()>.01:
            trace.append(dict(segment=ix,text=g['parts'][ix],source=g['keys'][int(before.argmax())],target=g['keys'][int(p.argmax())]))
    return p[m:q],flow,local,trace
