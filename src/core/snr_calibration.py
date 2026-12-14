from __future__ import annotations
import math
import numpy as np
from .grpo_one_step import apply_pair_swap


def pearson(x,y):
    a=np.asarray(x,dtype=np.float64); b=np.asarray(y,dtype=np.float64)
    if a.size<2 or b.size!=a.size or np.std(a)==0 or np.std(b)==0: return float('nan')
    return float(np.corrcoef(a,b)[0,1])


def _average_ranks(x):
    x=np.asarray(x,dtype=np.float64)
    order=np.argsort(x,kind='mergesort'); ranks=np.empty(len(x),dtype=np.float64)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]: j+=1
        ranks[order[i:j]]=(i+j-1)/2.0+1.0
        i=j
    return ranks


def spearman(x,y):
    return pearson(_average_ranks(x),_average_ranks(y))


def summary_stats(x):
    a=np.asarray(x,dtype=np.float64)
    if not a.size: return {'n':0,'mean':None,'std':None,'min':None,'max':None}
    return {'n':int(a.size),'mean':float(a.mean()),'std':float(a.std(ddof=0)),'min':float(a.min()),'max':float(a.max())}


def signal_to_noise(signal,noise_std):
    return float(abs(signal)/(noise_std+1e-30))

__all__=['apply_pair_swap','pearson','spearman','summary_stats','signal_to_noise']
