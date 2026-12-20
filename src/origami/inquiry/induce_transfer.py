"""A candidate difference combined with a context measurement by a learned bilinear form."""
import numpy as np
from .induce_readout import make_views

def views(d,p):
    v=make_views(d,p)
    x=v['x'].sum(2)/v['valid'].sum(1)[:,None,None]
    return x,np.concatenate([v['z'],v['p'],x],2),v['q']

def evaluate(d,p,w):
    x,u,q=views(d,p)
    a=x if int(w['compact']) else u
    return a@w['main']+((a@w['cross'])*q[:,None,:]).sum(2)
