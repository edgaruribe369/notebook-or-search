"""One dot per project: the length that the law predicts, A / c with A = 0.20 from practice, against the best single length in hindsight (looked at after the marks).   Usage: dots.py OUT ...   writes data/dots.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *

A, D = .20, []
for out in sys.argv[1:]:
    t = Table(out); P = t.places('base')
    for q in np.unique(t.pro):
        i = np.flatnonzero(t.pro == q); n = int(t.need[i].sum())
        if len(i) < 10 or n < 100: continue
        N, p, s = t.N[i], t.p[i], t.need[i].mean(); r = np.sort(np.concatenate([P[j] for j in i]))
        for M in (3e3, 1e4, 3e4, 1e5):
            c = B * p.mean() / (s * M); K = np.unique(np.round(np.geomspace(1, N.max(), 200)).astype(int)); cost = np.array([(B * p * np.minimum(k, N)).sum() for k in K]) + M * (len(r) - np.searchsorted(r, K, side='right')); j = int(np.argmin(cost)); near = K[cost <= 1.02 * cost[j]]
            k = int(np.ceil(A / c)); law = (B * p * np.minimum(k, N)).sum() + M * np.sum(r > k)
            D.append(dict(set=t.names[int(t.s['set'][i[0]])], project=int(q), M=int(M), needs=n, sessions=len(i), notes=int(N.max()), c=float(c), law=k, best=int(K[j]), low=int(near.min()), high=int(near.max()), whole=bool(K[j] >= N.max()), regret=float(law / cost[j] - 1), nothing=float(M * len(r) / cost[j]), everything=float((B * p * N).sum() / cost[j])))
json.dump(D, open('data/dots.json', 'w'))
q = lambda v: np.round(np.quantile(v, (.1, .25, .5, .75, .9)), 3).tolist()
for M in (3e3, 1e4, 3e4, 1e5):
    for g, X in (('local', [d for d in D if d['M'] == M and not d['set'].startswith('al')]), ('cloud', [d for d in D if d['M'] == M and d['set'].startswith('al')]), ('all', [d for d in D if d['M'] == M])):
        Y = [d for d in X if not d['whole'] and d['law'] < d['notes']]
        print(int(M), g, len(X), 'projects,', len(Y), 'beyond the switch; law', q([d['law'] for d in Y]), 'best', q([d['best'] for d in Y]), 'best / law', q([d['best'] / d['law'] for d in Y]), 'law inside the 2% range', round(float(np.mean([d['low'] <= d['law'] <= d['high'] for d in Y])), 2), 'regret', q([d['regret'] for d in X]), 'mean', round(float(np.mean([d['regret'] for d in X])), 3), 'correlation of logs', round(float(np.corrcoef(np.log([d['law'] for d in Y]), np.log([d['best'] for d in Y]))[0, 1]), 2) if len(Y) > 5 else '')
