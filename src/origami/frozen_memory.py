"""Bounded prompts over an external chronology. Explicit grammar, no learned parameters."""
from collections import Counter
import math
import re


def select_rows(rows, q, method, limit=8):
    """Return ordered source indices. Latest binding wins. Dependencies may be stale."""
    if len(rows) < limit:
        raise ValueError('short history')
    if method=='tail':
        return list(range(len(rows)-limit,len(rows)))
    if method=='lexical':
        keys=sorted(range(len(rows)),key=lambda i:(q[0] in rows[i],i))
        return sorted(keys[-limit:])
    latest={u:i for i,(u,_,_) in enumerate(rows)}
    if method=='recent':
        return sorted(latest.values())[-limit:]
    if method=='graph':
        # Conventional pointer traversal after constructing the latest-value index.
        path=[]
        node=q[0]
        while node in latest and len(path)<limit:
            idx=latest[node]
            if idx in path: raise ValueError('loop')
            path.append(idx)
            _,rel,node=rows[idx]
            if rel==q[1]:break
    elif method=='relation':
        # Backward dependency closure. Scan in reverse, ignoring shadowed bindings.
        # Repeat only if a required binding is later than its parent.
        node=q[0]
        path=[]
        while len(path)<limit:
            found=False
            for i in range(len(rows)-1,-1,-1):
                u,rel,v=rows[i]
                if u!=node:continue
                if i in path: raise ValueError('loop')
                path.append(i)
                found=True
                node=v
                if rel==q[1] or len(path)==limit:break
                if latest.get(node, -1)>=i:break
            if not found or rows[path[-1]][1]==q[1]:break
    else:raise ValueError(method)
    # Same fillers and order for both. The root fact comes first in the path.
    other=sorted(set(latest.values())-set(path),reverse=True)
    return list(reversed(other[:limit-len(path)]))+list(reversed(path))


def words(text):
    return re.findall('[a-z0-9]+',text.lower())


def source_rank(summary_list,prefix):
    """BM25 over a local window, plus sentence-local pair evidence. Index is per query."""
    docs=[words(s) for s in summary_list]
    query=list(dict.fromkeys(words(prefix)))
    df=Counter(w for doc in docs for w in set(doc))
    n=len(docs)
    idf={w:math.log((n+1)/(df[w]+.5)) for w in query}
    mean=max(1.,sum(map(len,docs))/n)
    scores=[]
    for doc in docs:
        freq=Counter(doc)
        hits=[w for w in query if w in freq]
        first=sum(idf[w]*2.2*freq[w]/(freq[w]+1.2*(.25+.75*len(doc)/mean)) for w in hits)
        pair=0.
        for i,a in enumerate(hits):
            for b in hits[i+1:]:
                distance=min(abs(j-k) for j,t in enumerate(doc) if t==a for k,v in enumerate(doc) if v==b)
                pair+=math.sqrt(idf[a]*idf[b])/(1+distance/4)
        scores.append((first,pair,len(hits)))
    return scores
