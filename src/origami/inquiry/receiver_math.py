"""Candidate arithmetic values and the receiver's derivative in input coordinates."""
from itertools import permutations
import re
import numpy as np
from .directional import attention

def programs(x):
    """Each tuple has a value, derivative, operator family and ordered inputs."""
    eye=np.eye(len(x))
    for i,a in enumerate(x):
        yield a,eye[i],0,(i,)
    for i,j in permutations(range(len(x)),2):
        a,b=x[i],x[j];u,v=eye[i],eye[j];p=(i,j)
        if i<j:
            yield a+b,u+v,1,p
            yield a*b,b*u+a*v,2,p
        yield a-b,u-v,3,p
        if b:yield a/b,(u-v*a/b)/b,4,p
    for i,j,k in permutations(range(len(x)),3):
        a,b,c=x[i],x[j],x[k];u,v,w=eye[i],eye[j],eye[k];p=(i,j,k)
        if i<j:
            yield a+b-c,u+v-w,5,p
            yield c-a-b,w-u-v,6,p
            if j<k:yield a+b+c,u+v+w,7,p
            yield (a+b)*c,c*(u+v)+(a+b)*w,8,p
            yield a*b-c,b*u+a*v-w,9,p
            yield a*b+c,b*u+a*v+w,10,p
            if c:yield (a+b)/c,(u+v-w*(a+b)/c)/c,11,p
        yield (a-b)*c,c*(u-v)+(a-b)*w,12,p
        if c:yield (a-b)/c,(u-v-w*(a-b)/c)/c,13,p

def amounts(t,c,h):
    body=c['body']+' '+c['q']
    mass=attention(t,body,h)
    tokens=list(re.finditer(r'\d+(?:\.\d+)?',body))
    x=np.array([float(v[0]) for v in tokens])
    assert 2<=len(x)<=5
    # Pool heads by layer, with a separate channel for high concentration.
    a=np.array([mass(v.start(),v.end()) for v in tokens]).reshape(len(tokens),4,16)
    a=np.c_[a.mean(2),a.max(2)]
    a=a/np.maximum(a.sum(0),1e-9)
    return x,tokens,a

def cues(s):
    s=' '+s.lower()+' '
    return [int(any(' '+term in s for term in group.split('|'))) for group in [
        'more|larger|greater|difference|fewer|less|than','left|remain|rest|still','altogether|total|together|in all|sum',
        'each|every|per |equally|equal | a day| a week','start|initial|original|before|at first','end|after|now|final',
        'got|added|received|bought|gain|picked|found|increas','lost|ate |gave|off|spent|used|took|sold|remove|decreas',
        'cost|price|pay|money|dollar|$','divide|share|split|group|pack|row|box|bag','how many|how much','some|few']]
def math_design(t,c,h,native):
    x,tokens,a=amounts(t,c,h)
    q=c['q'].lower();s=c['body'].lower()+' '+q
    target=set(re.findall('[a-z]+',q))-set('the a an do how much does did were are many on there he she in have'.split())
    local=[]
    for i,tok in enumerate(tokens):
        tail=s[tok.end():tokens[i+1].start() if i+1<len(tokens) else len(c['body'])].split('.')[0]
        left=s[:tok.start()].rsplit('.',1)[-1]
        words=re.findall('[a-z]+',tail)[:4]
        local.append([i,len(x)-i,x[i],x[i]==x.max(),x[i]==x.min(),
                      len(set(words)&target),len(set(words[:2])&target),len(set(left.split()[-4:])&target),
                      *cues(left[-36:]+' '+tail[:32])[:10]])
    local=np.array(local,float)
    progs=[z for z in programs(x) if np.isfinite(z[0]) and abs(z[0])<=1.e12]
    values=np.array([z[0] for z in progs])
    idx=np.array([list(p)+[-1]*(3-len(p)) for _,_,_,p in progs])
    fam=np.array([op for _,_,op,_ in progs])
    d=np.stack([g for _,g,_,_ in progs])
    r=d/np.maximum(abs(d).sum(1,keepdims=True),1e-8)
    # Center over the actual observed quantities, not a padded list.
    signed=r-r.mean(1,keepdims=True)
    absolute=abs(r)-abs(r).mean(1,keepdims=True)
    loc=np.vstack([local,np.zeros(local.shape[1])])[idx]
    k=len(progs)
    agree=np.zeros(k) if native is None else np.isclose(values,native,atol=1.e-6,rtol=0).astype(float)
    text=np.column_stack([values,abs(values),abs(values-np.round(values))<1e-6,
           (values>=0),values>x.max(),values<x.min(),fam,np.eye(14)[fam],
           (idx>=0).sum(1),loc.reshape(k,-1),np.tile([len(x),*cues(q),*cues(c['body'])],(k,1))])
    # All operand-specific attention is available to the matched conventional ranker.
    ptr=np.vstack([a,np.zeros(a.shape[1])])[idx].reshape(k,-1)
    j=np.c_[signed@a,absolute@a]
    return values,idx,fam,dict(cpu=text,answer=agree[:,None],pointer=ptr,joint=j)
