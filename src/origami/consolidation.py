"""Training-only target construction. Application uses ordinary model weights."""
import numpy as np


def interaction(states):
    """Orthogonal projection on the query-by-assignment interaction."""
    x=np.asarray(states)
    if x.ndim!=2 or len(x)%4 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError('need finite ordered four-view states')
    z=x.reshape(-1,4,x.shape[-1])
    signed=np.array([1,-1,-1,1],np.float32)[None,:,None]
    return (signed*(z*signed).mean(1,keepdims=True)).reshape(x.shape)


def displacement(recipient,donor,mode='orig'):
    """Desired change to the single-prompt representation, with attribution controls."""
    if recipient.shape!=donor.shape:raise ValueError('incompatible views')
    a=interaction(recipient)
    b=interaction(donor)
    if mode=='raw':return donor-recipient
    if mode=='amplify':
        return a*(np.linalg.norm(b,axis=1,keepdims=True)/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-6)-1)
    if mode=='swap':
        if len(a)%8:raise ValueError('twin worlds required')
        b=b.reshape(-1,2,4,b.shape[-1])[:,::-1].reshape(a.shape)
    elif mode=='rotate':return np.roll(b-a,a.shape[-1]//2,axis=-1)
    elif mode!='orig':raise ValueError(mode)
    return b-a


def match_loss(mx,state,target,scale):
    """Scale uses a single training-set displacement RMS. Only student receives gradients."""
    return mx.mean(mx.square((state.astype(mx.float32)-mx.stop_gradient(target))/scale))
