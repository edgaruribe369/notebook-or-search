"""Looked at afterwards, no mark: a memory file of which only 200 lines are ever loaded.   Usage: cut200.py OUT ...    writes data/cut200.json
first200 = the oldest 200 notes (an append-only file, cut at the end), newest200 = the 200 notes written last, last200 / base200 = 200 lines sorted by past use, one = the one-number list  min(N, 0.2 s M / (b p)) by base.
Bills per session in tokens of fresh input, M = 10,000, 20 tokens per headline.  Three groups: all projects; projects that ever have more than 200 notes; only their sessions that start with more than 200 notes."""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

A, S0 = .20, 3.
prior = json.load(open('data/prior.json')); R = {}


def one_number(t, M):
    """as in exam_e.py: needs per session and price factor are means over the earlier sessions of the project, mixed with three practice sessions"""
    K = np.zeros(len(t.N))
    for q in np.unique(t.pro):
        i = np.flatnonzero(t.pro == q); p = np.cumsum(np.r_[S0 * prior['p'], t.p[i]])[:-1]; s = np.cumsum(np.r_[S0 * prior['needs'], t.need[i]])[:-1]; K[i] = np.ceil(A * s * M / (B * p))
    return K


for out in sys.argv[1:]:
    t = Table(out); t.n['first'] = t.n['item'] + 1; t.n['newest'] = t.n['N'] - t.n['item']; assert t.n['newest'].min() >= 1
    for g, m in both(t):
        big = {q for q in np.unique(t.pro[m]) if t.N[t.pro == q].max() > 200}; has = np.isin(t.pro, list(big)); X = R[f'{out} {g}'] = {}
        for M in (3e3, 1e4, 3e4):
            K1 = one_number(t, M); L = dict(everything=t.bill('base', 10**9, M), nothing=t.bill('base', 0, M), one=t.bill('base', K1, M)) | {f'{e}{k}': t.bill(e, k, M) for e in ('first', 'newest', 'last', 'base') for k in (200, 100, 20)} | dict(first_one=t.bill('first', K1, M), last_one=t.bill('last', K1, M))
            for name, k in (('all projects', m), ('projects above 200 notes', m & has), ('their sessions above 200 notes', m & has & (t.N > 200))):
                if not k.any(): continue
                pro = np.unique(t.pro[k]); rng = np.random.default_rng(3); draw = rng.integers(0, len(pro), (2000, len(pro))); x = X.setdefault(name, dict(projects=len(pro), sessions=int(k.sum()), needs=int(t.need[k].sum()), notes=float(t.N[k].mean()))); Y = x[str(int(M))] = dict(K=float(np.minimum(K1, t.N)[k].mean()))
                for a, v in L.items():
                    s = np.array([(v[k & (t.pro == q)].sum(), L['one'][k & (t.pro == q)].sum()) for q in pro]); D = s[draw].sum(1); D = D[:, 1] / D[:, 0]; Y[a] = float(v[k].mean()); Y[a + ' one costs'] = [float(s[:, 1].sum() / s[:, 0].sum())] + [float(z) for z in np.quantile(D, (.05, .95))]; Y[a + ' better in'] = float(np.mean(s[:, 1] < s[:, 0]))
        x = X
        for name, x in X.items():
            f = lambda a, e, K: float(np.mean(np.concatenate([t.places(e)[j] for j in np.flatnonzero(a)]) <= K))
            k = dict([('all projects', m), ('projects above 200 notes', m & has), ('their sessions above 200 notes', m & has & (t.N > 200))])[name]; x['hits'] = {e: f(k, e, 200) for e in ('first', 'newest', 'last', 'base')}
            w = B * float((t.p * np.minimum(200, t.N))[k].mean()); s = float(t.need[k].mean()); x['needs_per_session'] = s; pro = np.unique(t.pro[k]); x['break_even'] = {}           # price of a miss from which 200 lines are better than nothing
            for e in ('first', 'newest', 'last', 'base'):
                v = np.array([(B * (t.p * np.minimum(200, t.N))[k & (t.pro == q)].sum(), sum(np.sum(t.places(e)[j] <= 200) for j in np.flatnonzero(k & (t.pro == q)))) for q in pro]); rng = np.random.default_rng(4); D = v[rng.integers(0, len(pro), (2000, len(pro)))].sum(1); x['break_even'][e] = [float(v[:, 0].sum() / v[:, 1].sum())] + [float(z) for z in np.quantile(D[:, 0] / D[:, 1], (.05, .95))]
            print('    200 lines are better than nothing from this price of a miss on:', {a: [round(z) for z in b] for a, b in x['break_even'].items()}, '| other prices:', {M: {a: round(x[M][a]) for a in ('nothing', 'first200', 'base200', 'one', 'base20')} for M in ('3000', '30000')}, 'one / first200', {M: [round(z, 2) for z in x[M]['first200 one costs']] for M in ('3000', '10000', '30000')}, 'mean lines', {M: round(x[M]['K']) for M in ('3000', '10000', '30000')})
            y = x['10000']; print(f"{out} {g}, {name}: {x['projects']} projects, {x['sessions']} sessions, mean {x['notes']:.0f} notes, one-number list {y['K']:.0f} lines | hits of 200 lines", {a: round(b, 2) for a, b in x['hits'].items()}); print('    bills', {a: round(y[a]) for a in L}); print('    the one-number list costs ... times', {a: [round(z, 2) for z in y[a + ' one costs']] + [round(y[a + ' better in'], 2)] for a in L if a != 'one'})
old = {}
try: old = json.load(open('data/cut200.json'))
except FileNotFoundError: pass
json.dump(old | R, open('data/cut200.json', 'w'), indent=1)
