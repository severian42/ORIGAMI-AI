"""Question-dependent path selection, for the two-option convention exercise only."""
from .induce_paths import path_scores

def cascade(item,models,first='directed'):
    for k in (first,'absolute'):
        z=path_scores(item,models[k])
        if abs(z[0]-z[1])>=1.e-10:
            return int(z[1]>z[0]),k,z
    return None,'abstain',z
