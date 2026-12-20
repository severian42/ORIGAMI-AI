"""Training-only multi-view losses for two independent binary interventions."""
def relational_loss(mx,hidden,kind):
    """Each pair of worlds uses the same ABBA target order. No scoring head."""
    if len(hidden)%8:raise ValueError("need pairs of four-view worlds")
    z=hidden.astype(mx.float32).reshape(-1,8,hidden.shape[-1])
    def normalize(a):
        return a*mx.rsqrt(mx.sum(a*a,axis=-1,keepdims=True)+1.e-8)
    if kind=='ce':return mx.array(0.)
    if kind=='contrast':
        h=normalize(z)
        s=(h@h.transpose(0,2,1))/.07
        eye=mx.eye(8)
        y=mx.array([0,1,1,0,0,1,1,0])
        same=(y[:,None]==y[None,:]).astype(mx.float32)-eye
        return mx.mean(mx.logsumexp(s-1.e4*eye,axis=-1)-mx.sum(s*same,axis=-1)/3)
    if kind=='reconstruct':
        # Same-answer counterpart is a stopped-gradient reconstruction target.
        a=normalize(z)
        return 10*mx.mean(mx.sum((a-mx.stop_gradient(a[:,mx.array([3,2,1,0,7,6,5,4])]))**2,axis=-1))
    if kind=='sham':
        # Exchange the second query in twin worlds. Labels and order intact.
        z=z[:,mx.array([0,1,6,7,4,5,2,3])]
    elif kind not in ('orig','pair'):raise ValueError(kind)
    z=z.reshape(-1,4,z.shape[-1])
    a,b,c,d=[z[:,i] for i in range(4)]
    def agreement(x,y):
        return mx.mean(1-mx.sum(normalize(x)*normalize(y),axis=-1))
    # Across query and assignment changes the signed answer direction should recur.
    query=agreement(a-c,d-b)
    if kind=='pair':return query
    return .5*(query+agreement(a-b,d-c))
