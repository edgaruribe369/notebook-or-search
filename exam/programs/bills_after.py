"""Looked at afterwards: the bills of simple and learned lists sorted by base, with the controls that a strict reader asked for.     Usage: bills_after.py OUT ...     writes data/bills_after.json
fixed60 = 60 lines for everybody;  scaled = 50 M / 10,000 lines for everybody (knows the price of a miss, not the project);  one = min(N, 0.2 s M / (b p));  rule = the learned length (sealed before the first exam);  hindsight = the best single length of every project."""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

A, S0 = .20, 3.
prior = json.load(open('data/prior.json')); R = json.load(open('data/bills_after.json')) if os.path.exists('data/bills_after.json') else {}


def one_number(t, M):
    K = np.zeros(len(t.N))
    for q in np.unique(t.pro):
        i = np.flatnonzero(t.pro == q); p = np.cumsum(np.r_[S0 * prior['p'], t.p[i]])[:-1]; s = np.cumsum(np.r_[S0 * prior['needs'], t.need[i]])[:-1]; K[i] = np.ceil(A * s * M / (B * p))
    return K


for out in sys.argv[1:]:
    t = Table(out)
    for g, m in both(t):
        X = R[f'{out} {g}'] = {}; pros = np.unique(t.pro[m])
        for M in (3e3, 1e4, 3e4, 1e5):
            L = dict(everything=('base', 10**9), nothing=('base', 0), last20=('last', 20), base20=('base', 20), fixed50=('base', 50), fixed60=('base', 60), fixed100=('base', 100), scaled=('base', max(1, round(50 * M / 1e4))), one=('base', one_number(t, M)), rule=('base', t.rule('base', M, prior)), learned_order=('chance', t.rule('chance', M, prior)))
            x = X[str(int(M))] = {k: float(t.bill(*v, M)[m].mean()) for k, v in L.items()}; x['hindsight'] = float(sum((m & (t.pro == q)).sum() * t.best_fixed('base', M, m & (t.pro == q))[1] for q in pros) / m.sum()); x['lines of one'] = float(np.minimum(L['one'][1], t.N)[m].mean())
            print(f'{out} {g} M {M:.0f}', {k: round(v / x['rule'], 3) for k, v in x.items() if k != 'lines of one'}, 'one / scaled', round(x['one'] / x['scaled'], 3), 'one / 60', round(x['one'] / x['fixed60'], 3))
json.dump(R, open('data/bills_after.json', 'w'), indent=1)
