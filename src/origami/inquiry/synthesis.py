"""Frozen short-answer synthesis. Explicit evidence and no output vocabulary restriction."""
import numpy as np
from .search import pair, chunks, sub
from .reader import Frozen, ids, pack, render, LIMIT, STEPS, END
from .policy import clean

START='<|startoftext|>'
USER=START+'<|im_start|>user\n'
ASSIST='<|im_end|>\n<|im_start|>assistant\n<think></think>'
DIRECT=('forward','reverse','short','example','completion','quote')

def result(r,words,probs):
    # One line per answer. Keep raw output and all emitted tokens through EOS.
    raw=r.result(words,probs)
    s=''
    for j in range(1,len(raw['tokens'])+1):
        s=r.t.decode(raw['tokens'][:j])
        if '\n' in s.lstrip(' \t') and s.split('\n')[0].strip():
            break
    text=raw['answer'].split('\n')[0].strip()
    return dict(raw,text=text,finished=raw['ended'] or '\n' in raw['answer'],
                confidence=float(np.mean(raw['logp'][:j])))

def fit(t,lead,tail,cols,fraction=.5):
    room=LIMIT-len(lead)-len(tail)-1
    assert room>=32
    a,b=cols
    i=min(len(a),max(int(room*fraction),room-len(b)))
    return lead+a[:i]+ids(t,'\n')+b[:room-i]+tail

def direct(t,c,key,kind):
    ab=pack(t,c,key)
    if kind in ('forward','reverse'):
        return render(t,c,ab,'AB' if kind=='forward' else 'BA')
    q=ids(t,c['question'])[:34]
    a,b=[v[0] for v in ab]
    if kind=='short':
        return fit(t,ids(t,USER+'Read and answer in a few words. Omit explanations.\n'),
                   ids(t,'\n')+q+ids(t,ASSIST),[a,b])
    if kind=='example':
        demo='Reply with the answer only, as in this example.\nQ: Where is the Eiffel Tower?\nA: Paris\n\n'
        return fit(t,ids(t,USER+demo),ids(t,'\nQ: ')+q+ids(t,'\nA:'+ASSIST),[b,a])
    if kind=='completion':
        return fit(t,ids(t,START+'Answer questions briefly using the facts.\nFacts: Rome is the capital of Italy.\nQ: What is the capital of Italy?\nA: Rome\n\nFacts: '),
                   ids(t,'\nQ: ')+q+ids(t,'\nA:'),[a,b])
    if kind=='quote':
        return fit(t,ids(t,USER+'Extract the exact answer from the text. Output only the answer, no sentence.\n'),
                   ids(t,'\nQuestion: ')+q+ids(t,ASSIST+'Answer:'),[a,b])
    raise ValueError(kind)

import re
from collections import Counter
from .search import terms

def _title(s):
    return s.split(' (')[0].strip()

def _pivots(source,target,q):
    """Candidate mentions grounded in both documents, including shared names."""
    title=_title(target['title'])
    body=' '.join(target['sentences'])
    target_terms=set(chunks(body))
    seen=set()
    for i,line in enumerate(source['sentences']):
        words=chunks(line)
        if sub(chunks(title),words):
            yield i,title,True
        for x in re.findall(r"\b[^\W\d_][\w-]*",line):
            k=x.casefold()
            if (i,k) in seen or not x[0].isupper() or len(x)<3:continue
            seen.add((i,k))
            if k not in target_terms or k in q or k in chunks(title):continue
            yield i,x,False

def represent(c,key):
    """Build both conventional and residual bindings without access to answers."""
    docs=c['docs']
    question=chunks(c['question'])
    q=set(question)
    freq=Counter(w for d in docs for w in set(chunks(d['title']+' '+' '.join(d['sentences']))))
    weight={w:float(np.log((len(docs)+1)/(freq[w]+.5))+.25) for w in q}
    def mass(v):return sum(weight[w] for w in sorted(q.intersection(v)))
    norm=max(mass(q),.01)
    candidates=[]
    for a,b in (key,key[::-1]):
        s,t=docs[a],docs[b]
        front=set(chunks(s['title']))
        src=[set(chunks(y)) for y in s['sentences']]
        dst=[set(chunks(y)) for y in t['sentences']]
        anch=mass(front)/norm
        for i,name,title in _pivots(s,t,q):
            pv=set(chunks(name))
            eligible=[j for j,x in enumerate(dst) if title or pv<=x]
            if not eligible:continue
            local=q-front-pv
            hit=src[i]&local
            remaining=local-hit
            # Conditional on the anchor, what does this alignment add over
            # reassigning the bridge to every other sentence in each source?
            first=mass(hit)/norm
            lift=first-sum(mass(x&local) for x in src)/(norm*len(src))
            background=sum(mass(x&remaining) for x in dst)/(norm*len(dst))
            prior=.65*anch+.55*title+.13*(a==key[0])+.05/(i+1)-.25*bool(q&pv)
            for j in eligible:
                end=mass(dst[j]&local)/norm
                gain=mass(dst[j]&remaining)/norm
                duplicate=mass(dst[j]&hit)/norm
                ordinary=prior+first+end+.15/(1+j)
                interaction=lift+gain-background-duplicate
                residual=prior+first+gain+.15/(1+j)+.85*interaction
                candidates.append(dict(anchor=a,target=b,source_sentence=i,target_sentence=j,
                    pivot=name,observed=True,title=title,ordinary=ordinary,residual=residual,
                    interaction=interaction,unresolved=list(dict.fromkeys(w for w in question if w in remaining))))
    if not candidates:
        a,b=key
        candidates=[dict(anchor=a,target=b,source_sentence=0,target_sentence=0,
            pivot=_title(docs[b]['title']),observed=False,title=True,ordinary=0.,residual=0.,
            interaction=0.,unresolved=list(dict.fromkeys(question)))]
    out={}
    for mode in ('ordinary','residual'):
        ordered=sorted(candidates,key=lambda v:-v[mode])
        best=ordered[0]
        alt=next((v for v in ordered if v['pivot'].casefold()!=best['pivot'].casefold()),None)
        out[mode]=dict(best,margin=None if alt is None else best[mode]-alt[mode],
                       rival=alt['pivot'] if alt else _title(docs[best['anchor']]['title']))
    return out

STYLES=('bind','read','resolve')
def condition(t,c,key,reps,kind):
    """Generate a prompt from a typed, inspectable two-source path."""
    mode,style=kind.split('_')
    r=reps['ordinary' if mode=='ordinary' else 'residual']
    a,b=r['anchor'],r['target']
    q=ids(t,c['question'])[:34]
    # The only field altered by wrong and blank is the intermediate name.
    name=r['pivot'] if mode not in ('wrong','blank') else (r['rival'] if mode=='wrong' else '?')
    pivot=ids(t,name)[:14]
    residual=mode not in ('ordinary','plain')
    focus=' '.join(r['unresolved'][:6]) if residual else ' '.join(list(dict.fromkeys(chunks(c['question'])))[:6])
    if mode=='blank':focus='?'
    cue=ids(t,'\nFollow: ')+pivot+ids(t,'\nFind: ')+ids(t,focus)[:12]
    if style=='bind':
        lead=ids(t,USER+'Give only the exact short answer.\n')
        tail=cue+ids(t,'\nQuestion: ')+q+ids(t,ASSIST)
    elif style=='read':
        lead=ids(t,START+'Facts:\n')
        tail=cue+ids(t,'\nQ: ')+q+ids(t,'\nShort answer:')
    elif style=='resolve':
        lead=ids(t,USER+'Use the link to answer in as few words as possible.\n')
        tail=ids(t,'\n')+q+cue+ids(t,ASSIST+'Answer:')
    else:raise ValueError(kind)
    # Reserve the same evidence capacity for every intervention, even blank.
    cap=LIMIT-len(lead)-len(tail)+len(pivot)+len(ids(t,focus)[:12])-26-1
    assert cap>=60
    cols=[]
    for idx,j,budget in [(a,r['source_sentence'],cap*2//5),(b,r['target_sentence'],cap-cap*2//5)]:
        doc=c['docs'][idx]
        title=ids(t,doc['title']+':')[:16]
        ss=doc['sentences']
        ranked=[j]+[h for h in range(len(ss)) if h!=j]
        vals=title+ids(t,' '+' '.join(ss[h] for h in ranked))
        cols.append(vals[:budget])
    return lead+cols[0]+ids(t,'\n')+cols[1]+tail

def decision_features(c,answers):
    texts=[clean(a['text']) for a in answers]
    quoted=[' '+clean(c['docs'][i]['title']+' '+' '.join(c['docs'][i]['sentences']))+' '
            for i in answers[0]['pair']]
    return np.array([[a['confidence'],float(a['finished']),
                      float(bool(x) and (x in ('yes','no') or any(' '+x+' ' in s for s in quoted))),
                      texts.count(x)-1,-min(10,len(x.split()))/10]
                     for a,x in zip(answers,texts)])

def select(c,answers,weights):
    return int((decision_features(c,answers)@np.asarray(weights)).argmax())
