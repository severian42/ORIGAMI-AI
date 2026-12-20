"""Order-sensitive equality walks over raw text. No lookup of the local operator."""
import re
from collections import Counter,defaultdict
from itertools import product

def trace(c,radius,mode='directed'):
    idx=defaultdict(list)
    for i,w in enumerate(re.findall(r'\w+',c['passage'].casefold())):idx[w].append(i)
    edges=[(i,j) for locs in idx.values() for i,j in product(locs,repeat=2) if i!=j]
    adjacent=defaultdict(list)
    for i,j in edges:
        for x in range(i-radius,i+radius+1):
            if x!=i:adjacent[x].append((i,j))
    def candidate(opt):
        counts=Counter()
        for a in set(re.findall(r'\w+',opt.casefold())):
            for u in idx[a]:
                for i,j in adjacent[u]:
                    if j==u:continue
                    dx=i-u
                    pairs=adjacent[j]
                    if mode=='pool':
                        for locs in idx.values():
                            for x in locs:
                                for k,l in adjacent[x]:
                                    if l!=x:counts[f'{dx},{k-x}']+=1
                        continue
                    for k,l in pairs:
                        if k in (u,i) or l in (u,i,j):continue
                        dy=k-j
                        if mode=='edges':
                            counts[f'x{dx}']+=1;counts[f'y{dy}']+=1
                        elif mode=='absolute':counts[f'{abs(dx)},{abs(dy)}']+=1
                        else:
                            order=''.join(str(t) for t in sorted(range(5),key=(u,i,j,k,l).__getitem__))
                            counts[f'{dx},{dy},{order}']+=1
        return counts
    return [candidate(opt) for opt in c['options']]

def path_scores(c,model):
    features=trace(c,model['radius'],model['mode'])
    return [sum(model['weights'].get(k,0.)*v for k,v in sorted(f.items())) for f in features]
