"""Numbers and curves for the paper, after the marks were counted: exact switch sizes, tail curves, real growth.   writes data/switch.json, data/curves.json, data/growth.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both, pooled
from switch import switch

S, C, G = {}, {}, {}
Y = np.r_[0, .01, .02, .03, .05, .075, np.arange(.1, 1.001, .05)]
for out in ('exam_local', 'exam_cloud'):
    if not os.path.exists(f'data/{out}.npz'): continue
    t = Table(out)
    for g, m in both(t):
        s, p = t.need[m].mean(), t.p[m].mean(); S[g] = {}; U = {}
        for e in ('words', 'static', 'last', 'times', 'base', 'chance'):
            r, N, _ = pooled(t, e, m & (t.known if e in TEXT else True)); U[e] = (r - 1) / (N - 1); C[f'{e} {g}'] = [(float(y), float(np.mean((r - .5) / N > 1 - y))) for y in Y]
        for M in (3e3, 1e4, 3e4, 1e5): c = B * p / (s * M); S[g][str(int(M))] = {e: switch(u, c) for e, u in U.items()} | dict(c=c)
        # real growth: sessions sorted into classes by the number of notes; bill of the whole list against the best single share of the list in hindsight
        edges = [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 10**6]; G[g] = {}
        for e in ('words', 'base'):
            row = []
            for a, b in zip(edges, edges[1:]):
                k = m & (t.N >= a) & (t.N < b) & (t.known if e in TEXT else True)
                if k.sum() < 15 or t.need[k].sum() < 30: continue
                c = B * p / (s * 1e4); r = np.concatenate([t.places(e)[i] for i in np.flatnonzero(k)]); n = np.concatenate([np.full(len(t.places(e)[i]), t.N[i]) for i in np.flatnonzero(k)]); x = np.sort(r / n); F = np.arange(1, len(x) + 1) / len(x); N = np.average(t.N[k])
                best = min(1., c * N, float(np.min(c * N * x + 1 - F))); row.append(dict(notes=float(np.exp(np.mean(np.log(t.N[k])))), mean_notes=float(N), sessions=int(k.sum()), needs=len(r), whole=float(c * N), best=best, ratio=float(c * N / best)))
            G[g][e] = row
if 'words local' in C: C['words'], C['base'] = C['words local'], C['base local']
json.dump(S, open('data/switch.json', 'w'), indent=1); json.dump(C, open('data/curves.json', 'w')); json.dump(G, open('data/growth.json', 'w'), indent=1)
for g in S: print(g, S[g])
for g in G:
    for e in G[g]: print(g, e, [(round(x['notes']), x['needs'], round(x['ratio'], 2)) for x in G[g][e]])
