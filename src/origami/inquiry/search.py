"""Question-conditioned evidence search. No entity, predicate or answer vocabulary."""
from collections import Counter
import itertools,math,re,unicodedata
import numpy as np

IGNORE=set('in a an or are this these its on and be for to of is at also was with by has have from that the it as which between what who where when how did do does were their they both same he she his her than into about whom whose had been'.split())
PAIRS=np.array(list(itertools.combinations(range(10),2)),dtype=int)

def terms(s):
    return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold())

def chunks(s):
    return [w for w in terms(s) if w not in IGNORE]

def sub(a,b):
    return bool(a) and ' '+' '.join(a)+' ' in ' '+' '.join(b)+' '

def prepare(case):
    docs=case['docs']
    if len(docs)!=10:raise ValueError('This benchmark reader takes ten passages')
    q=chunks(case['question'])
    titles=[chunks(d['title'].split(' (')[0]) or chunks(d['title']) for d in docs]
    sentences=[[chunks(s) for s in d['sentences']] for d in docs]
    body=[sum(s,[]) for s in sentences]
    raw=[a+b for a,b in zip(titles,body)]
    df=Counter(w for v in raw for w in set(v))
    wt={w:math.log(11/(n+.5))+.25 for w,n in df.items()}
    qt={w for w in q if w in wt}
    mass=lambda v:sum(wt[w] for w in sorted(v))
    denom=max(mass(qt),1.e-6)
    avg=max(1,np.mean(list(map(len,raw))))
    bm=[];title=[];cov=[];per=[]
    for i,v in enumerate(raw):
        count=Counter(v)
        bm.append(sum(wt[w]*2.2*f/(f+1.2*(.25+.75*len(v)/avg)) for w,f in count.items() if w in qt))
        t=set(titles[i]); hit=mass(t & qt)
        title.append(.45*hit/max(mass(t),.01)+.25*hit/denom+.3*sub(titles[i],q))
        cov.append(set(v)&qt)
        per.append([mass(qt.intersection(s))/denom for s in sentences[i]])
    bm=np.array(bm)
    bm=bm/max(.001,bm.max())
    return q,titles,sentences,body,wt,qt,denom,bm,np.array(title),cov,per

def features(case):
    q,tt,ss,body,wt,qt,n,bm,title,cov,per=prepare(case)
    mass=lambda v:sum(wt[w] for w in sorted(v))
    link=np.zeros((10,10));bind=link.copy()
    for j,t in enumerate(tt):
        if not t:continue
        ts=set(t)
        for i,v in enumerate(body):
            if i==j or not ts.intersection(v):continue
            hit=mass(ts.intersection(v))/mass(ts)
            literal=sub(t,v)
            link[i,j]=(.8*literal+.2*hit if literal else .28*hit**2)
            if not literal:continue
            # Remove question words explained by the mentioned title itself.
            rest=qt-ts
            loc=np.array([mass(rest.intersection(s))/n for s in ss[i]])
            m=np.array([sub(t,s) for s in ss[i]],float)
            # Signed change over the mean of all cyclic within-article alignments.
            bind[i,j]=float(np.dot(m,loc)/max(m.sum(),1)-loc.mean())
    features=[]
    for i,j in PAIRS:
        union=mass(cov[i]|cov[j])/n
        qdiff=mass(cov[i]^cov[j])/n
        # Downweight links due to words already in the question.
        left=set(body[i])-qt;right=set(body[j])-qt
        sim=mass(left&right)/max(1,math.sqrt(mass(left)*mass(right)))
        bridge=max(link[i,j],link[j,i])
        attach=max(link[i,j]*(.25+.75*bm[i]),link[j,i]*(.25+.75*bm[j]))
        # Inverse recovery of residual question after accounting for each source.
        # Supplying extra words from an unrelated source is a decoy unless connected.
        def joint(a,b,kind):
            gap=mass(cov[b]-cov[a])/n
            origin=.6*bm[a]+.4*title[a]
            unexplained=1-mass(set(tt[b])&qt)/max(.01,mass(set(tt[b])))
            if kind=='walk':return link[a,b]*(.25+.75*bm[a])*unexplained
            if kind=='global':return link[a,b]*(origin*(.4+gap)*unexplained+gap)
            if kind=='place':return link[a,b]*(.25+.75*bm[a])*unexplained+1.5*bind[a,b]
            return link[a,b]*(origin*(.4+gap)*unexplained+gap)+1.5*bind[a,b]
        effect,walk,glob,place=[max(joint(i,j,k),joint(j,i,k)) for k in ('full','walk','global','place')]
        features.append([bm[i]+bm[j],title[i]+title[j],union,qdiff,sim,bridge,attach,effect,
                         walk,glob,place])
    return np.array(features),bm+title

def grids():
    # Both graph and relational grids tune the same base weights.
    doc=[(1,w,0,0,0,0,0,0,0,0) for w in (0,.25,.5,1,2,4)]
    graph=[];rel=[]
    for title,coverage,similarity,gain in itertools.product((.25,.75,1.5,3.),(0.,1.,3.),(0.,1.),(.25,.6,1.,1.6,2.5)):
        common=(1.,title,coverage,0.,similarity)
        for mix in (0.,.5,1.):
            graph.append(common+(gain*mix,gain*(1-mix),0.,0.,0.))
            rel.append(common+(gain*mix,0.,gain*(1-mix),0.,0.))
    def project(j):
        return np.array([tuple(list(w[:7])+[w[7] if k==j else 0. for k in range(7,11)]) for w in rel])
    return dict(doc=np.array(doc),graph=np.array(graph),walk=project(8),orig=project(7),global_only=project(9),place_only=project(10))

def rank(f,w):
    return np.argmax(f[...,:len(w)]@np.asarray(w),axis=-1)

def pair(case,w):
    f,priority=features(case)
    ids=PAIRS[rank(f,w)].tolist()
    return sorted(ids,key=lambda x:-priority[x])
