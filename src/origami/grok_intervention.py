"""Forecast the next interval and decide whether to apply compression."""
import numpy as np
try:
    from .intervention import choose
except ImportError:
    from intervention import choose

def measurements(x,basis):
    """The 15 common coordinates include time, past actions and task-neutral telemetry."""
    base=x[...,:15]
    if basis=='telemetry':return base
    direct,control,false=x[...,15:21],x[...,21:27],x[...,27:33]
    if basis=='raw':return np.concatenate([base,direct,control],-1)
    if basis=='broken':direct=false
    if basis not in ('orig','broken'):raise ValueError(basis)
    return np.concatenate([base,direct-control,control],-1)

def forecast(model,x,basis):
    """Fitted numeric ensemble. Outputs are accuracy and utility under each action."""
    u=measurements(x,basis)
    if 'mean' in model:
        z=np.clip((u-model['mean'])/model['scale'],-5,5)
        # Quadratic terms capture progress-dependent treatment effects.
        z=np.concatenate([z,z*z],-1)
        return z@model['weights']+model['offset']
    nodes=model['nodes']
    u=np.atleast_2d(u).astype('f')
    result=np.zeros((len(u),4))
    for tree in nodes:
        idx=np.zeros(len(u),int)
        while True:
            leaf=tree[idx,0]<0
            if leaf.all():break
            j,cut,l,r=tree[idx,:4].T
            child=np.where(u[np.arange(len(u)),j.astype(int)]<=cut,l,r)
            idx=np.where(leaf,idx,child).astype(int)
        result+=tree[idx,4:]
    return (result/len(nodes)).reshape((*x.shape[:-1],4))

class GrokController:
    """One irreversible release, with hysteresis and a finite spend window.
    Call at the start of each 50-update block. The caller supplies no test labels.
    """
    def __init__(self,config,model=None):
        self.cfg=config
        self.model=model
        self.phase='wait'
        self.start=None
        self.stop=None
        self.trace=[]
    def step(self,step,x):
        if step!=len(self.trace)*50:raise ValueError("expected consecutive 50-step decisions")
        c=self.cfg
        dose=c.get('strength',.8)
        pred=np.full(4,np.nan)
        mode=c['mode']
        if mode=='fixed':
            start=step>=c['on']
            release=step>=c['off']
        elif mode=='memory':
            start=x[3]<=c['threshold']
            release=step>=c['off']
        elif mode=='replay':
            level=float(c['doses'][step//50])
            self.phase='replay'
            self.trace.append(dict(step=step,phase=self.phase,strength=level,prediction=pred.tolist()))
            return level
        else:
            pred=forecast(self.model,x,c['basis'])
            gap=pred[3]-pred[2]
            # Predicted utility differences plus the configured tolerance for
            # temporary damage before longer-term effects can become visible.
            tolerance=c['tol'] if self.phase=='wait' else c['hold']
            net=gap+tolerance
            selected=int(choose([max(net,0.)],[max(-net,0.)],[1.]))==0
            start=step>=50 and x[3]<c['threshold'] and selected
            release=step>=c['off'] or (step>=700 and
                     (not selected or pred[0]>=c['ready']))
        if self.phase=='wait' and start and not release:
            self.start=step
            self.phase='induce'
        elif self.phase in ('induce','sustain'):
            if release:
                self.stop=step
                self.phase='release'
            else:self.phase='sustain'
        level=dose if self.phase in ('induce','sustain') else 0.
        self.trace.append(dict(step=step,phase=self.phase,strength=level,prediction=pred.tolist()))
        return level
