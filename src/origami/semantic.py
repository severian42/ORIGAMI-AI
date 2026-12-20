"""Offline, label-blind evidence selection and labeled demonstration retrieval."""
import time
import numpy as np

def texts(row):
    if 'docs' in row:
        return [row['question']]+[(d['title']+' '+' '.join(d['sentences'])).strip() for d in row['docs']]
    return [row['question']]+list(row['examples'])

class LocalEncoder:
    """Mean pooling for an on-disk sentence transformer. No custom checkpoint code."""
    def __init__(self,path):
        from transformers import AutoModel,AutoTokenizer
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.net=AutoModel.from_pretrained(path,local_files_only=True).eval()

    def __call__(self,strings,limit=160):
        import torch
        batch=48
        order=np.argsort([len(s) for s in strings])
        out=np.empty((len(strings),self.net.config.hidden_size),np.float32)
        tokens=positions=0
        with torch.inference_mode():
            for a in range(0,len(order),batch):
                ids=order[a:a+batch]
                b=self.tok([strings[i] for i in ids],truncation=True,padding=True,max_length=limit,return_tensors='pt')
                h=self.net(**b).last_hidden_state
                m=b['attention_mask'].unsqueeze(-1)
                out[ids]=torch.nn.functional.normalize((h*m).sum(1)).numpy()
                tokens+=int(m.sum());positions+=m.numel()
        self.stats=dict(tokens=tokens,positions=positions)
        return out

from .inquiry.search import features, PAIRS, grids, prepare
from .integrated.memory import Memory

def gram(x,n):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)!=n+1 or not np.isfinite(x).all(): raise ValueError('Expected a finite row for query and each candidate')
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if (norm<1.e-9).any(): raise ValueError('Zero embedding')
    x=x/norm
    return x@x.T

def pair_bank(row,x):
    """Conventional evidence, then additional relational columns, over all 45 unordered pairs."""
    g=gram(x,10);a=g[0,1:]; h=g[1:,1:]
    f,priority=features(row)
    bm,title=prepare(row)[7:9]
    i,j=PAIRS.T
    # The conventional model already sees a graph, pair interactions and directed links.
    cols=[*f[:,[0,1,2,3,4,5,6,8]].T,h[i,j]]
    for v in (bm,title,a,priority):
        cols.extend([v[i]+v[j],np.minimum(v[i],v[j]),np.maximum(v[i],v[j])])
    cols.extend([(a[i]+a[j])/np.sqrt(np.maximum(1.e-8,2+2*h[i,j])),a[i]*a[j],h[i,j]*np.maximum(a[i],a[j])])
    base=np.stack(cols,axis=1)
    # r is the Gram matrix left when the query direction is removed.
    # Compare an edge with each endpoint's other possible partners.
    r=h-np.outer(a,a)
    scale=np.sqrt(np.maximum(1.e-9,r.diagonal()))
    r=r/np.outer(scale,scale)
    np.fill_diagonal(r,0)
    null=(r.sum(1,keepdims=True)-r)/8
    z=r-null
    # Remaining query energy explained by the second document conditional on the first.
    inc=(a[None,:]-a[:,None]*h)**2/np.maximum(1.e-8,1-h*h)
    np.fill_diagonal(inc,0)
    extra=[*f[:,[7,9,10]].T,r[i,j],(z+z.T)[i,j],np.minimum(z,z.T)[i,j],
           (z*a[:,None]+z.T*a[None,:])[i,j],np.minimum(inc,inc.T)[i,j],np.maximum(inc,inc.T)[i,j],
           (inc+inc.T)[i,j]-(a[i]**2+a[j]**2)]
    return f,base,np.stack(extra,axis=1),bm,a,priority

def top(v):return np.argsort(-np.asarray(v),kind='stable')[:2].tolist()

class PairSelector:
    """Fit once on ten-document cases, then select an answer-blind pair."""
    def __init__(self,relational=True):
        self.relational=relational
    def matrix(self,banks,broken=False):
        a=np.stack([b[1] for b in banks])
        if self.relational:
            z=np.stack([b[2] for b in banks])
            if broken:z=np.roll(z,11,axis=1)
            a=np.concatenate([a,z],axis=-1)
        return a
    def fit(self,banks,support,dev,dev_support):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        start=time.perf_counter()
        def target(sets):
            y=np.array([np.all(PAIRS==sorted(v),axis=1) for v in sets],int)
            if not (y.sum(1)==1).all():raise ValueError('Expected two distinct in-range support IDs')
            return y
        x=self.matrix(banks);x=x.reshape(-1,x.shape[-1]);y=target(support).ravel()
        truth=target(dev_support)
        def hit(score):return int(truth[np.arange(len(dev)),score.argmax(1)].sum())
        walk=grids()['walk']
        scores=np.stack([b[0] for b in dev])@walk.T
        w=np.argmax([hit(t) for t in scores.transpose(2,0,1)])
        self.walk=walk[w]
        self.models={'walk':None,'linear':make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=600)),
                     'trees':HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=12,l2_regularization=1,early_stopping=False,random_state=31)}
        self.results={}
        self.cost={}
        for name,model in self.models.items():
            t=time.perf_counter()
            if model is not None:model.fit(x,y)
            self.cost[name]=time.perf_counter()-t
            self.results[name]=hit(self.score(dev,name))
        self.chosen=max(self.results,key=self.results.get)
        self.seconds=time.perf_counter()-start
        return self
    def score(self,banks,method=None,broken=False):
        name=method or self.chosen
        if name=='walk':return np.stack([b[0] for b in banks])@self.walk
        x=self.matrix(banks,broken)
        return self.models[name].decision_function(x.reshape(-1,x.shape[-1])).reshape(len(banks),-1)
    def select(self,banks,**kwargs):
        ids=PAIRS[self.score(banks,**kwargs).argmax(1)]
        return [sorted(p.tolist(),key=lambda i:-b[5][i]) for p,b in zip(ids,banks)]
    def retrieve(self,row,encoder):
        return self.select([pair_bank(row,encoder(texts(row)))])[0]

def demonstration_bank(row,x,broken=False):
    """Class and example scores. A class may be a context-local anonymous symbol."""
    labels=np.asarray(row['labels'])
    n=len(labels);c=len(row['choices'])
    if labels.ndim!=1 or not np.issubdtype(labels.dtype,np.integer) or c<2 or (labels<0).any() or (labels>=c).any() or len(row['examples'])!=n:raise ValueError('Invalid support labels')
    y=np.eye(c)[labels];count=y.sum(0)
    if min(count)<2:raise ValueError('Supply at least two demonstrations per class')
    g=gram(x,n);q=g[0,1:];k=g[1:,1:]
    bm=Memory(row['examples']).retrieve(row['question'],n,'bm25')
    lex=np.zeros(n)
    for d in bm:lex[d['id']]=d['score']
    lex/=max(1.e-9,lex.max())
    def best(v):return np.array([v[labels==i].max() for i in range(c)])
    ridge=lambda l:q@np.linalg.solve(k+l*np.eye(n),y)
    centroid=q@y/np.sqrt(np.maximum(np.diag(y.T@k@y),1.e-8))
    hybrid=q+.18*lex
    bank={'bm25':(best(lex),lex),'dense':(best(q),q),'hybrid':(best(hybrid),hybrid),
          'centroid':(centroid,q),'ridge':(ridge(.15),q),'ridge1':(ridge(1.),q)}
    # Estimate how much each example's similarity varies with the class of a probe.
    # Leave that example out and discount generic matches, preserving main effects.
    off=k-np.eye(n)
    own=(off*(y@y.T)).sum(1)/(count[labels]-1)
    background=(off*(1-y@y.T)).sum(1)/(n-count[labels])
    reliability=own-background
    # Within-class scatter describes nuisance directions. Whiten query and centers in this metric.
    p=np.eye(n)-(y/count)@y.T
    r=np.eye(n)-np.ones((n,n))/n
    def whiten(l):
        W=p@np.linalg.solve(p@k@p+l*np.eye(n),p)
        v=(q-k.mean(0))@(np.eye(n)-W@k)@r
        s=r@(k-k@W@k)@r
        return v@y/np.sqrt(np.maximum(np.diag(y.T@s@y),1.e-8)),v
    v=q-background+.25*reliability
    bank['contrast']=(best(v),v)
    bank['corrected']=(best(v)+v@y/count,v)
    for l in (.1,1.):
        a,b=whiten(l)
        bank['within'+str(l)]=(a,b)
    if broken:
        for key in list(bank)[6:]:
            a,b=bank[key];bank[key]=(np.roll(a,1),b)
    return bank

def exemplars(row,bank,method):
    a,v=bank[method];lab=np.array(row['labels'])
    if method in ('bm25','dense','hybrid'):return top(v)
    return [int(np.argmax(np.where(lab==i,v,-np.inf))) for i in top(a)]

def combine(logits,scores,weight):
    """Mix standardized reader and example scores without comparing incompatible logit scales."""
    def z(x):
        x=np.asarray(x,float)
        if not np.isfinite(x).all():raise ValueError('Non-finite score')
        return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1.e-8)
    if not 0<=weight<=1 or np.shape(logits)!=np.shape(scores):raise ValueError('Incompatible scores or weight')
    return (1-weight)*z(logits)+weight*z(scores)
