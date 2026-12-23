"""Looked at afterwards: the file that is cut at 200 lines, with a price of a miss that grows with the length of the session (data/miss_kinds.json, classes of model calls).    Usage: cut_length.py OUT ...     writes data/cut_length.json
Every session pays the price of its own length class for every needed note that is not shown.   all = all search calls;  without_named = without searches inside files that the command names itself;   10000 = one price for all (as in cut200.py)."""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

A, S0 = .20, 3.
prior, KIND = json.load(open('data/prior.json')), json.load(open('data/miss_kinds.json'))['length']; E = np.array([0] + [k['high'] for k in KIND])
R = json.load(open('data/cut_length.json')) if os.path.exists('data/cut_length.json') else {}


def one_number(t, M):
    K = np.zeros(len(t.N))
    for q in np.unique(t.pro):
        i = np.flatnonzero(t.pro == q); p = np.cumsum(np.r_[S0 * prior['p'], t.p[i]])[:-1]; s = np.cumsum(np.r_[S0 * prior['needs'], t.need[i]])[:-1]; K[i] = np.ceil(A * s * M / (B * p))
    return K


for out in sys.argv[1:]:
    t = Table(out); t.n['first'] = t.n['item'] + 1; z = np.digitize(np.maximum(t.s['T'], 1), E) - 1; K1 = one_number(t, 1e4)
    lists = dict(nothing=('base', 0), first200=('first', 200), base200=('base', 200), one=('base', K1), everything=('base', 10**9)); shown, miss = {}, {}
    for n, (e, K) in lists.items(): K = np.minimum(np.broadcast_to(K, t.N.shape), t.N); shown[n] = B * t.p * K; miss[n] = np.array([np.sum(r > k) for r, k in zip(t.places(e), K)])
    for g, m in both(t):
        for name, k in (('above 200 notes', m & (t.N > 200)), ('all', m)):
            X = R[f'{out} {g} {name}'] = dict(sessions=int(k.sum())); pro = np.unique(t.pro[k])
            for kind, price in dict(all=np.array([x['M'] for x in KIND])[z], without_named=np.array([x['without_named'] for x in KIND])[z], fixed=np.full(len(z), 1e4)).items():
                c = {n: shown[n] + price * miss[n] for n in lists}; x = X[kind] = dict(price=float(np.sum(price[k] * t.need[k]) / t.need[k].sum())) | {n: float(c[n][k].mean()) for n in lists}
                x['first200 / nothing'], x['base200 / nothing'], x['one / nothing'], x['one / first200'] = (float(c[a][k].sum() / c[b][k].sum()) for a, b in (('first200', 'nothing'), ('base200', 'nothing'), ('one', 'nothing'), ('one', 'first200')))
                x['projects where first200 loses to nothing'] = float(np.mean([c['first200'][k & (t.pro == q)].sum() > c['nothing'][k & (t.pro == q)].sum() for q in pro])); print(f'{out} {g} {name}, {kind}:', {a: (round(v) if v > 50 else round(v, 3)) for a, v in x.items()})
json.dump(R, open('data/cut_length.json', 'w'), indent=1)
