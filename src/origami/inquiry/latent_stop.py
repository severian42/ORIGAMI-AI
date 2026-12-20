"""Sign-preserving shortcut for the fixed-depth signed loop. No accuracy guarantee."""
import time
import numpy as np
from .latent_runtime import LatentReceiver
from .latent_graph import channels,edge_score,quotient,cavity
from .latent_observe import record,encode

def bounded(L,scale,damp,steps):
    if not 1<=steps<=8 or not 0<damp<=1 or scale<0:raise ValueError('Invalid message budget')
    if not np.isfinite(L).all() or L.shape[1:]!=(7,7) or np.any(L[:,6,6]!=0):
        raise ValueError('Expected finite loop-free 7 by 7 graphs')
    direct=scale*(L[:,6,1]-L[:,6,0])
    # Each incoming half-message has magnitude <= |scale L_ij|/2.
    # From zero, damping bounds the first t updates by 1-(1-damp)^t of that.
    bound=scale*(1-(1-damp)**(steps-1))*np.abs(L[:,6,2:6]).sum(1)
    early=np.abs(direct)>bound+1.e-10*(1+bound+np.abs(direct))
    paths=[[float(s)] for s in direct]
    if not early.all():
        for i,z in zip(np.flatnonzero(~early),cavity(L[~early],scale,damp,steps)):
            paths[i]=z.tolist()
    return paths,bound,early

class BoundedReceiver(LatentReceiver):
    methods=dict(LatentReceiver.methods,bounded='quot_loop')
    def batch(self,cases,method='summary'):
        if method!='bounded':return super().batch(cases,method)
        if not 1<=len(cases)<=24:raise ValueError('Use batches of 1 to 24')
        spec=self.models['quot_loop']['spec']
        start=time.perf_counter()
        inputs=[encode(self.reader.t,c) for c in cases]
        raw=record(self.reader,inputs)
        tick=time.perf_counter()
        X=channels(raw,self.center)
        L=quotient(edge_score(X[spec['view']],spec['edge']),spec['rho'])
        paths,bounds,early=bounded(L,spec['scale'],spec['damp'],spec['steps'])
        end=time.perf_counter()
        return [dict(answer='AB'[int(s[-1]>0)],index=int(s[-1]>0),method=method,
               native='AB'[int(z[1]>z[0])],margin=s[-1],round_margins=s,
               changed_across_rounds=any((v>0)!=(s[-1]>0) for v in s),
               stopped_early=bool(e),movement_bound=float(b),
               generations=1,positions=max(len(q['seq']) for q in inputs),
               batch_size=len(cases),batch_seconds=end-start,readout_seconds=end-tick)
               for s,z,b,e in zip(paths,raw['z'],bounds,early)]
