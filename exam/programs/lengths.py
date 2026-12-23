"""How does the best length change while real memories grow?   Sessions in classes by the number of notes; best share of the list in hindsight for each class (theorem 3).   writes data/lengths.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

G = {}
for out in ('exam_local', 'exam_cloud'):
    t = Table(out)
    for g, m in both(t):
        s, p = t.need[m].mean(), t.p[m].mean(); G[g] = {}
        for e in ('base', 'words'):
            row = []
            for a, b in zip([20, 40, 80, 160, 320, 640, 1280, 2560], [40, 80, 160, 320, 640, 1280, 2560, 10**6]):
                k = np.flatnonzero(m & (t.N >= a) & (t.N < b) & (t.known if e in TEXT else True))
                if len(k) < 15 or t.need[k].sum() < 100: continue
                N, P = t.N[k], [t.places(e)[i] for i in k]; d = dict(notes=float(np.exp(np.log(N).mean())), sessions=len(k), needs=int(t.need[k].sum()))
                r, n = np.concatenate(P), np.repeat(N, [len(x) for x in P]); d['end'] = end_share(r, n); d['places'] = [float(x) for x in np.quantile(r, (.25, .5, .75, .9))]
                for M in (1e4,):
                    Ks = np.unique(np.round(np.geomspace(1, N.max(), 80)).astype(int)); c = B * p / (s * M); cost = np.array([c * np.minimum(K, N).mean() * len(k) * s + np.sum(r > K) for K in Ks]) / len(k) / s; j = int(np.argmin(cost)); near = Ks[cost <= 1.02 * cost[j]]
                    d['K'], d['low'], d['high'], d['found'] = int(Ks[j]), int(near.min()), int(near.max()), float(np.mean(r <= Ks[j]))
                row.append(d); print(g, e, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in d.items()}, flush=True)
            G[g][e] = row
json.dump(G, open('data/lengths.json', 'w'), indent=1)
