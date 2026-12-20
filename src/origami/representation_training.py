"""Train with two views of a question-by-assignment intervention.

Every eight adjacent prompts must follow ABBA ABBA. The two quartets express
the same facts and queries under different nuisance transformations.
"""
def interaction(mx, h):
    x=h.astype(mx.float32).reshape(-1,2,4,h.shape[-1])
    return ((x[:,:,0]-x[:,:,1])+(x[:,:,3]-x[:,:,2]))*.25

def unit(mx,x):
    return x*mx.rsqrt((x*x).sum(-1,keepdims=True)+1e-8)

def loss_and_write(mx,hidden,method,strength=0.5):
    """Return training-only scalar penalty and modified final-position activations."""
    from .representation import relational_loss
    if len(hidden)%8 or hidden.ndim!=2:raise ValueError('Expected [8*worlds,hidden]')
    if method in ('ce','contrast','reconstruct'):
        return relational_loss(mx,hidden,method),hidden
    if method not in ('orig','minus_q','minus_u','minus_s','sham','whole','quality'):
        raise ValueError(method)
    # Swap complete same-label pairs across worlds/views. Marginal labels stay fixed.
    idx=mx.array([0,1,6,7,4,5,2,3])
    x=hidden.astype(mx.float32).reshape(-1,8,hidden.shape[-1])
    if method=='sham':x=x[:,idx]
    if method=='whole':
        # Conventional interpolation with the equivalent full hidden state.
        y=x.reshape(-1,2,4,x.shape[-1])
        y=y+strength*(y[:,::-1]-y)
        return relational_loss(mx,hidden,'contrast'),y.reshape(hidden.shape).astype(hidden.dtype)
    q=relational_loss(mx,x.reshape(hidden.shape),'orig')
    if method=='quality':return q,hidden
    z=interaction(mx,x)
    stable=1-(unit(mx,z[:,0])*unit(mx,z[:,1])).sum(-1).mean()
    aux=(q if method!='minus_q' else 0.)+(.5*stable if method!='minus_s' else 0.)
    if method=='minus_u':return aux,hidden
    # Keep each view's mean and both main effects. Only transport the interaction.
    signs=mx.array([1.,-1.,-1.,1.])[None,None,:,None]
    y=x.reshape(-1,2,4,x.shape[-1])+strength*(z[:,::-1]-z)[:,:,None]*signs
    y=y.reshape(x.shape)
    if method=='sham':y=y[:,idx]
    return aux,y.reshape(hidden.shape).astype(hidden.dtype)
