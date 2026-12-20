"""G42: precommit a path, intervene on its address, then choose an answer."""
import hashlib
import numpy as np
from .reader import ids
from .search import chunks, sub, terms
from .synthesis import represent, USER, ASSIST

WIDTH = 144
VIEWS = ((0,0), (0,1), (1,0), (1,1))


def address(case, key):
    """The path is fixed without seeing any answer proposal."""
    candidates = represent(case, key)
    p = candidates['residual']
    docs = case['docs']
    q = set(chunks(case['question']))
    # When a name occurs literally only in the question's anchor title,
    # keep the path but orient it away from that title.
    a,b = p['anchor'], p['target']
    i,j = p['source_sentence'], p['target_sentence']
    affinity = [len(set(chunks(d['title'])) & q) for d in docs]
    reverse = (not p['title'] and p['observed'] and affinity[b] > affinity[a])
    if reverse:
        a,b,i,j = b,a,j,i
    residual = q - set(chunks(docs[a]['sentences'][i]))
    def rival_score(h):
        words = set(chunks(docs[b]['sentences'][h]))
        return (len(words & residual) + int(sub(chunks(p['rival']), list(chunks(docs[b]['sentences'][h])))),
                len(words & q), -h)
    other = [h for h in range(len(docs[b]['sentences'])) if h != j]
    alternate = (b,max(other,key=rival_score)) if other else (a,i)
    priority = hashlib.sha256(case['question'].encode()).digest()[0] % 2
    return dict(binding=p, ordinary=candidates['ordinary'], start=(a,i), end=(b,j),
                rival=alternate, reverse=reverse, order=priority)


def sentence(c,coord):
    d,j = coord
    return c['docs'][d]['sentences'][j]


def probes(t,c,path):
    """Swap only single-token keys. Double swaps preserve the requested text."""
    keys = [ids(t,z) for z in (' A',' B')]
    assert all(len(x)==1 for x in keys) and keys[0]!=keys[1]
    front = ids(t,USER+'Use only the specified record. Return a short answer.\n')
    end = ids(t,'\nQuestion: ')+ids(t,c['question'])[:34]+ids(t,'\nUse record')
    suffix = ids(t,'.')+ids(t,ASSIST+'Answer:')
    sep = ids(t,': ')
    nl = ids(t,'\n')
    cap = (WIDTH-len(front)-len(end)-len(suffix)-2*len(sep)-len(nl)-3)//2
    assert cap>=22
    records = []
    for coord in (path['end'],path['rival']):
        record = ids(t,c['docs'][coord[0]]['title'])[:9]+ids(t,' — ')+ids(t,sentence(c,coord))
        records.append(record[:cap])
    left = path['order']
    prompts = []
    for ask,assign in VIEWS:
        prompt = front+keys[left^assign]+sep+records[left]+nl
        prompt += keys[1^left^assign]+sep+records[1-left]+end+keys[ask]+suffix
        assert len(prompt)<=WIDTH
        prompts.append(prompt)
    return prompts


def prefix(t,text):
    if not text.strip():
        return []
    return sorted({ids(t,s)[0] for s in (text.strip(),' '+text.strip())})


def measure(reader, prompts, choices):
    """Materialize only next-token evidence on a shared slate of candidate strings."""
    mx = reader.mx
    h,_,_ = reader.prefill(prompts,WIDTH,cache=False)
    z = reader.m.model.embed_tokens.as_linear(h[:,-1]).astype(mx.float32)
    lp = z - mx.logsumexp(z,axis=1,keepdims=True)
    tokens = sorted({u for slate in choices for tokens in slate for u in tokens})
    if not tokens:
        tokens = [0]
    z = lp[:,mx.array(tokens)]
    mx.eval(z)
    raw = np.asarray(z).astype(float)
    index = {v:j for j,v in enumerate(tokens)}
    assert len(prompts)==4*len(choices)
    out=[]
    for i,slate in enumerate(choices):
        group = raw[i*4:i*4+4]
        out.append([[float(np.logaddexp.reduce(row[[index[u] for u in tok]]))
                     if tok else -60. for row in group] for tok in slate])
    return out


def contrast(x):
    """Last axis ordered as 00, 01, 10, 11."""
    a,b,c,d = np.moveaxis(np.asarray(x),-1,0)
    return (a-b-c+d)*.5
