"""Shared operational decision rule for training and inference."""
import numpy as np

def choose(gain, harm, cost, *, penalty=1., budget=None, axis=-1):
    """Maximize expected net benefit per unit cost, with -1 for abstention.

    The action dimension is removed. A count budget caps the number of
    interventions over the last remaining dimension, independently per batch.
    This is not a monetary knapsack solver. Stable ties favor earlier entries.
    """
    g,h,c=np.broadcast_arrays(*(np.asarray(x,dtype=float) for x in (gain,harm,cost)))
    if g.ndim==0 or not g.shape[axis] or not all(np.isfinite(a).all() for a in (g,h,c)) or (c<=0).any() or not np.isfinite(penalty) or penalty<0:
        raise ValueError("expected finite actions with positive costs and a nonnegative penalty")
    value=(g-penalty*h)/c
    best=value.max(axis=axis)
    accept=best>0
    if budget is not None:
        if not isinstance(budget,(int,np.integer)) or budget<0:
            raise ValueError("expected a nonnegative integer count")
        rank=np.argsort(-np.atleast_1d(best),axis=-1,kind="stable").argsort(axis=-1)
        accept=accept & (rank.reshape(best.shape)<budget)
    return np.where(accept,value.argmax(axis=axis),-1)
