"""Optional unanimity gate for independently scored versions of one word bank."""
import numpy as np
from .evidence_integration import pick


def agreement(scores, allowed, check_logits=None):
    """Return candidate columns and worst advantage, or -inf on disagreement.

    check_logits has shape (requests, slots, probes). A veto from any
    probe prevents adoption. No statistical independence is assumed.
    """
    if scores.ndim!=3 or len(scores)<2 or scores.shape[1:]!=allowed.shape:
        raise ValueError('expected at least two aligned scorers')
    decisions=[pick(head,allowed) for head in scores]
    j=decisions[0][0]
    margin=np.min([m for _,m in decisions],axis=0)
    ok=np.all([other==j for other,_ in decisions],axis=0)
    if check_logits is not None:
        z=check_logits
        if z.ndim!=3 or z.shape[:2]!=allowed.shape or z.shape[2]==0:
            raise ValueError('invalid response views')
        ok &= (z[np.arange(len(j)),j]>z[:,0]).all(1)
    return j,np.where(ok,margin,-np.inf)
