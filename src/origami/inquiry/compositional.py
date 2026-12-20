"""Four-way compositional memory. Only primitive cards enter fitting."""
from itertools import permutations
import numpy as np

COLORS=('red','blue','green','gold')
def blocks():
    # Cosets of the Klein four group of double swaps. Result labels are balanced.
    return np.array([[[v^mask for v in (0,*t)] for mask in range(4)]
                     for t in permutations((1,2,3))],np.int32)

def split():
    b=blocks()
    return b[[0,3,4]],b[1],b[[2,5]].reshape(8,4)

def center(a):
    return a-a.mean(-2,keepdims=True)-a.mean(-3,keepdims=True)+a.mean((-2,-3),keepdims=True)

def validate(card):
    if len(card)!=4 or any(type(i) not in (int,np.int32,np.int64) or not 0<=i<4 for i in card):
        raise ValueError('Expected four destinations numbered 0 through 3')
    return tuple(int(i) for i in card)
