"""Receiver-conditioned evidence transport. No references or offline predictions."""
import re
import numpy as np

def attention(t,s,h):
    off=t.encode(s,add_special_tokens=False).offsets
    assert len(off)==len(h)
    z=h.astype('d')
    w=np.exp(z-z.max(0));w/=w.sum(0)
    def mass(a,b):
        return w[[j for j,(i,k) in enumerate(off) if i<b and k>a]].sum(0)
    return mass

def place_input(c):
    return c['body']+' '+c['q']+'\nOptions:\n(A) '+c['options'][0]+'\n(B) '+c['options'][1]

def place_evidence(t,c,h,logits):
    """Information from the entity bindings and the receiver. No motion syntax features."""
    text=place_input(c);mass=attention(t,text,h)
    a=c['body'].split('. ')[0]
    roles=dict(re.findall(r'(\w+) at (\w+)',a))
    anchor=next(v for k,v in roles.items() if k in c['q'].split())
    demand=-1 if 'previously' in c['q'] else 1
    cities=c['options']
    amounts=np.zeros((2,2,64))
    for line in list(re.finditer(r'[^.]+',c['body']))[1:]:
        k=int(line.group().strip().split()[0]!=anchor)
        for i,x in enumerate(cities):
            m=re.search(r'\b'+re.escape(x)+r'\b',line.group())
            amounts[k,i]+=mass(line.start()+m.start(),line.start()+m.end())
    assert (amounts.sum(-1)>0).all()
    # Candidate contrasts in each record. The second difference removes a shared
    # preference for one candidate. Sign is oriented toward the requested time.
    lp=np.log(1e-9+amounts)
    diff=lp[:,0]-lp[:,1]
    p=np.log(1e-9+amounts.sum(0))
    pointer=np.r_[logits[0]-logits[1],p[0]-p[1]]
    joint=diff[0]-diff[1]
    common=np.r_[pointer,diff.mean(0),joint]
    return dict(pointer=pointer,common=common,orig=np.r_[common,demand*joint],
                separate=np.r_[common,demand*common],only=demand*joint,
                demand=demand,anchor=anchor)

def state_rule(c,anchor,demand):
    """Transparent grammar reference. Abstains on unknown wording."""
    line=next((s for s in c['body'].split('. ') if s.startswith(anchor+' ')),'')
    pat=r'\b(?:to|for|in) (\w+)' if demand>0 else r'\b(?:from|left|leaving) (\w+)'
    m=re.search(pat,line)
    return c['options'].index(m[1]) if m and m[1] in c['options'] else None

def ledger(s):
    prefix,menu=s.split('\nOptions:\n')
    opts=[x.split(') ',1)[1] for x in menu.splitlines()]
    first,actions=prefix.split('First,',1)
    record=first.split(': ',1)[1].split('.\n')[0]
    owners={}
    for line in record.split(', '):
        line=line.removeprefix('and ')
        name=line.split()[0]
        matches=[(len(x),i) for i,x in enumerate(opts) if line.endswith(' '+x)]
        if matches:owners[name]=max(matches)[1]
    events=re.findall(r'(\w+) and (\w+) (?:trade|swap|switch)\b',actions)
    target=actions.rsplit(', ',1)[-1].split()[0]
    if (len(owners)!=len(opts) or len(set(owners.values()))!=len(opts)
        or target not in owners or not events or any(x not in owners or y not in owners for x,y in events)):
        return None
    return owners,events,target,opts

def pullback(names,events,target):
    """Pull a receiver's one-hot functional back through a sequence of exchanges."""
    order=list(names)
    query=np.eye(len(order))[order.index(target)]
    for a,b in reversed(events):
        i,j=order.index(a),order.index(b)
        query[[i,j]]=query[[j,i]]
    return order[query.argmax()]

def track(t,problem,h,logits):
    mass=attention(t,problem,h)
    text,menu=problem.split('\nOptions:\n')
    opts=[x.split(') ',1)[1] for x in menu.splitlines()]
    prior=np.array(logits)
    cp=np.array([sum(mass(m.start(),m.end()).mean() for m in re.finditer(re.escape(x),text)) for x in opts])
    score=prior+np.log1p(100*cp)
    pointer=int(score.argmax())
    result=dict(pointer=pointer,orig=pointer,forward=pointer,wrong=pointer,other=pointer,coverage=0)
    graph=ledger(problem)
    if graph is None:return result
    owners,events,target,opts=graph
    back=owners[pullback(owners,events,target)]
    ordinary=owners.copy()
    for a,b in events:ordinary[b],ordinary[a]=ordinary[a],ordinary[b]
    assert ordinary[target]==back
    wrong=owners[pullback(owners,events[::-1],target)]
    other=owners[pullback(owners,events,next(n for n in owners if n!=target))]
    # Projection onto the feasible option set is a singleton when the graph is complete.
    return dict(pointer=pointer,orig=back,forward=ordinary[target],wrong=wrong,other=other,coverage=1)
