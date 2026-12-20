"""Read only the receiver's selected record. Separate semantic role from copy mass."""
import re
import numpy as np
from .directional import attention,place_input,place_evidence,state_rule

def local_features(t,c,h,logits):
    info=place_evidence(t,c,h,logits)
    mass=attention(t,place_input(c),h)
    target=info['anchor']
    lines=list(re.finditer('[^.]+',c['body']))[1:]
    def evidence(m):
        offsets=[re.search(r'\b'+re.escape(x)+r'\b',m.group()) for x in c['options']]
        return np.array([mass(m.start()+v.start(),m.start()+v.end()) for v in offsets])
    i=next(j for j,m in enumerate(lines) if m.group().strip().split()[0]==target)
    w=evidence(lines[i]);v=evidence(lines[1-i])
    ratio=lambda a:np.log(a[0]+1.e-9)-np.log(a[1]+1.e-9)
    # Contrast options within the SAME record. Neither time nor another
    # venue is needed to choose the projection axis at deployment.
    sign=info['demand']
    return dict(local=sign*ratio(w),plain=ratio(w),wrong=sign*ratio(v),
                collapsed=np.array([sign*ratio(w.mean(1))]),generic=np.r_[ratio(w),sign*ratio(w)],
                info=info)

def decode(t,c,h,logits,settings):
    feat=local_features(t,c,h,logits);info=feat['info']
    out={}
    for k,v in settings.items():
        if k in feat:vec=feat[k]
        else:vec=info[k]
        out[k]=int(vec@v['weights']>0)
    out.update(rule=state_rule(c,info['anchor'],info['demand']),
               wrong=int(feat['wrong']@settings['local']['weights']>0),
               reversed=1-out['local'],permuted=int(np.roll(feat['local'],13)@settings['local']['weights']>0))
    return out
