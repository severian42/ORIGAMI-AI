"""Candidate scoring on a fixed, precommitted evidence path. No label access."""
import numpy as np
from .commitment import contrast, sentence
from .search import terms, chunks, sub
from .synthesis import decision_features

FORMATS = ('forward','completion','quote','ordinary_resolve','residual_resolve')
BANKS = dict(direct=[0,1,2],ordinary=[0,2,3],standard_plus=[1,2,3],
             synthesis=[0,2,4],synthesis_plus=[1,2,4])
BASE = ('conf','done','quote','votes','short','binary','trace','in_question','pivot',
        'end','alternative','anchor','ordinary_end','observed_end','any_record',
        'first','second','third')
NEURAL = dict(cpu=(), absolute=('support','weak'), onechange=('support','weak','single'),
              free=('p00','p01','p10','p11'), signed=('support','weak','joint'),
              robust=('support','weak','joint','stable'))
EFFECTS = ('joint','stable')


def features(c, candidates, path, scores):
    base = decision_features(c,candidates)
    lp = np.array(scores,float)
    a,b,e,d = lp.T
    full = (a+d)/2
    joint = contrast(lp)
    values = {'support':full, 'weak':np.minimum(a,d),'single':a-b,
              'joint':joint, 'stable':np.minimum(a,d)-np.maximum(b,e),
              'p00':a,'p01':b,'p10':e,'p11':d}
    # Only the visible text and the proposed path enter this scorer.
    p = path['binding']
    op = path['ordinary']
    targets = [sentence(c,path[q]) for q in ('end','rival','start')]
    targets.append(sentence(c,[op['target'],op['target_sentence']]))
    texts = [terms(t) for t in targets]
    out = []
    for j,item in enumerate(candidates):
        x = terms(item['text'])
        hits = [float(sub(x,words)) for words in texts]
        polar = float(x in (['yes'],['no']))
        trace = float(not x or '<think' in item['text'].lower())
        out.append([*base[j],polar,trace,float(sub(x,terms(c['question']))),
                    float(x==terms(p['pivot'])),*hits,hits[0]*p['observed'],
                    max(hits),float(j==0),float(j==1),float(j==2)])
    v = np.array(out)
    assert v.shape==(3,len(BASE))
    values.update({name:v[:,i] for i,name in enumerate(BASE)})
    return values


def evaluate(values, policy, control='normal'):
    """Works on a single slate or arrays shaped [question,candidate]."""
    score = np.zeros_like(values['conf'],dtype=float)
    for k,w in policy['weights'].items():
        v=values[k]
        if k in EFFECTS:
            if control=='remove':v=0.
            elif control=='reverse':v=-v
            elif control=='roll':v=np.roll(v,1,axis=-1)
        score += w*v
    return score


def matrix(cases, slates, views, bank):
    cols = BANKS[bank]
    zs = [features(c,[s[j] for j in cols],v['path'],[v['logp'][j] for j in cols])
          for c,s,v in zip(cases,slates,views,strict=True)]
    return {k:np.array([v[k] for v in zs]) for k in zs[0]}


def fixed_menu(c, slate, view):
    """Equal-format profiles. Path selection and endpoint response are distinct."""
    z = features(c,slate,view['path'],view['logp'])
    # A direct graph join needs no additional LFM3 work. Prefer the first
    # named choice along the recovered sentence when multiple cities occur.
    def priority(coord):
        text = terms(sentence(c,coord))
        return np.array([1./(text.index(v)+1) if v in text else 0.
                         for v in (terms(a['text'])[0] for a in slate)])
    op=view['path']['ordinary']
    coord=(op['target'],op['target_sentence']) if op['target']==1 else (op['anchor'],op['source_sentence'])
    q=set(chunks(c['question']))
    winner=max(c['docs'][0]['sentences'],key=lambda t:len(q&set(chunks(t))))
    j=max(range(len(c['docs'][1]['sentences'])),key=lambda i:len(set(chunks(winner))&set(chunks(sentence(c,(1,i))))))
    return dict(join=priority((1,j)), ordinary=priority(coord), path=priority(view['path']['end']),
                support=z['support'], single=z['single'], joint=z['joint'],stable=z['stable'],
                inverse=-z['joint'],sham=np.roll(z['joint'],1))
