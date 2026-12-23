"""When should each single project have switched?  (after the marks, no mark of its own)
Law: N* = switch(places of the practice projects, c) with the project's own c = b p / (s M).   Observed: the size N0 and the list length K that make the whole bill of the project smallest in hindsight,
if the whole list is shown up to N0 notes and the first K headlines afterwards.   writes data/moment.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from switch import switch

prior = json.load(open('data/prior.json')); OUT = {}
for out in sys.argv[1:]:
    t = Table(out)
    for e in ('base', 'words'):
        P = t.places(e)
        for M in (1e4,):
            for q in np.unique(t.pro):
                i = np.flatnonzero((t.pro == q) & (t.known if e in TEXT else True))
                if len(i) < 10 or t.need[i].sum() < 30: continue
                N, p, s = t.N[i], t.p[i], t.need[i].mean(); c = B * p.mean() / (s * M); law = switch(np.array(prior['u'][e]), c); whole = B * p * N
                r = [P[j] for j in i]; Ks = np.unique(np.r_[0, np.round(np.geomspace(1, max(N.max(), 2), 40)).astype(int)]); short = np.array([B * p * np.minimum(K, N) + M * np.array([np.sum(x > K) for x in r]) for K in Ks])      # K x sessions
                sizes = np.unique(np.r_[0, N]); cost = np.array([(np.where(N <= a, whole, short)).sum(1).min() for a in sizes]); best = cost.min(); near = sizes[cost <= 1.01 * best]
                at = lambda a: float((np.where(N <= a, whole, short)).sum(1).min())
                OUT.setdefault(e, []).append(dict(set=t.names[t.s['set'][i[0]].astype(int)], project=int(q), sessions=len(i), notes=int(N.max()), needs=float(s), p=float(p.mean()), c=float(c), law=int(law), seen=int(sizes[int(np.argmin(cost))]), low=int(near.min()), high=int(near.max()), reached=bool(N.max() > law),
                                                  regret=at(law) / best - 1, always=float(whole.sum() / best), never=float(short.sum(1).min() / best), notebook=float(B * p.mean() * law)))
json.dump(OUT, open('data/moment.json', 'w'), indent=1)
q = lambda x: [round(float(v), 3) for v in np.quantile(x, (0, .1, .25, .5, .75, .9, 1))]
for e, L in OUT.items():
    for g, X in (('local', [x for x in L if not x['set'].startswith('al')]), ('cloud', [x for x in L if x['set'].startswith('al')]), ('all', L)):
        if not X: continue
        R = [x for x in X if x['reached']]; a = lambda k, Y=X: np.array([x[k] for x in Y], float)
        print(e, g, len(X), 'projects,', len(R), 'grew beyond N*; law N*', q(a('law')), '; for those beyond: law', q(a('law', R)) if R else '', 'seen', q(a('seen', R)) if R else '', 'seen/law', q(a('seen', R) / np.maximum(a('law', R), 1)) if R else '', '; law inside the 1% range', round(float(np.mean([x['low'] <= x['law'] <= x['high'] for x in R])), 2) if R else '',
              '; bill with the law against the best moment', q(a('regret', R)) if R else '', '; always whole', q(a('always', R)) if R else '', '; never whole', q(a('never', R)) if R else '', '; notebook at N*, tokens', q(a('notebook')))
