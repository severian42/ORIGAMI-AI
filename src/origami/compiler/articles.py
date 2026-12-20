"""Compile an untitled question and a shortlist of titled natural passages to one source."""
import numpy as np
from ..inquiry.search import prepare,sub,terms

def article_matrix(row):
    q,tt,ss,body,wt,qt,n,bm,title,cov,per=prepare(row)
    def mass(x):return sum(wt[t] for t in sorted(x))
    # Learn where the answer tends to appear. Both models receive a directed lexical graph.
    link=np.zeros((10,10));near=link.copy()
    for i in range(10):
        for j,t in enumerate(tt):
            if i==j or not t:continue
            ratio=mass(set(t).intersection(body[i]))/max(1.e-8,mass(set(t)))
            link[i,j]=1 if sub(t,body[i]) else ratio**2*.3
            local=[mass((qt-set(t)).intersection(s))/n for s in ss[i]]
            at=[v for s,v in zip(ss[i],local) if sub(t,s)]
            if at:near[i,j]=sum(at)/len(at)-sum(local)/len(local)
    strength=.65*bm+.35*title
    conventional=[];extra=[]
    for j in range(10):
        u=link[:,j];v=link[j];attachment=u*strength
        conventional.append([bm[j],title[j],mass(cov[j])/n,max(per[j],default=0),
            max(u),max(v),sum(u),sum(v),max(attachment),sum(attachment),
            max(v*strength),max(attachment)*(1-title[j]),len(body[j])**.5,len(tt[j])])
        # Residual relative to candidate rewiring with the same row sums. Query-conditioned
        # placement contrasts compare a local title mention with all alternative sentences.
        residual=u-(link.sum(1)-u)/8
        residual[j]=0
        additional=np.array([mass(cov[j]-s)/n for s in cov])
        extra.append([max(near[:,j]),min(near[:,j]),max(near[:,j]*strength),
            max(residual*strength),float(residual@strength),max(u*additional),
            max(u*(additional+strength)*(1-title[j])),max((u-v)*strength)])
    return np.array(conventional),np.array(extra)

def contains(doc,answer):
    a=terms(answer)
    return bool(a and sub(a,terms(doc['title']+' '+' '.join(doc['sentences']))))

def predict_scores(x,spec):
    x=np.asarray(x,float)
    if spec['kind']=='linear':return x@np.array(spec['coef'])+spec['bias']
    out=np.full(len(x),spec['bias'],dtype=float)
    for tree in spec['trees']:
        nodes=np.array(tree)
        ids=np.zeros(len(x),int)
        for _ in range(len(tree)):
            col,split,l,r,val=nodes[ids].T
            active=l>=0
            if not active.any():break
            go_left=x[np.arange(len(x)),col.astype(int)]<=split
            ids=np.where(active,np.where(go_left,l,r),ids).astype(int)
        else:raise ValueError('Invalid decision tree')
        out+=val
    return out

def fit_ranker(train,y,valid,vy):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    choices=[];out=[]
    for k in ['linear','trees']:
        x=train.reshape(-1,train.shape[-1]);z=valid.reshape(-1,x.shape[1])
        if k=='linear':
            transform=StandardScaler().fit(x)
            model=LogisticRegression(C=.3,max_iter=600).fit(transform.transform(x),y.ravel())
            coef=model.coef_[0]/transform.scale_
            spec=dict(kind=k,coef=coef.tolist(),bias=float(model.intercept_[0]-coef@transform.mean_))
            ref=model.decision_function(transform.transform(z))
        else:
            model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=9,l2_regularization=1,early_stopping=False,random_state=127).fit(x,y.ravel())
            trees=[]
            for weak, in model._predictors:
                tree=[]
                for v in weak.nodes:
                    leaf=bool(v['is_leaf'])
                    tree.append([int(v['feature_idx']),float(v['num_threshold']),-1 if leaf else int(v['left']),-1 if leaf else int(v['right']),float(v['value'])])
                trees.append(tree)
            spec=dict(kind=k,bias=float(model._baseline_prediction.item()),trees=trees)
            ref=model.decision_function(z)
        s=predict_scores(z,spec)
        np.testing.assert_allclose(s,ref,atol=1.e-8)
        score=int(vy[np.arange(len(vy)),s.reshape(vy.shape).argmax(1)].sum())
        choices.append(score);out.append(spec)
    return out[int(np.argmax(choices))],choices
