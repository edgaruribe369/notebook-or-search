"""The law of the overgrown file (marks_f.md).  If every doubling of a list finds the same share 0.69 A of the needs, then a memory that is q times larger than the switch A / c costs
    whole list / best list = q / (1 + ln q)      for q > 1,   and 1 for q <= 1,        q = (price of the whole list) / (A x price of missing everything)
A = 0.20 from the practice projects; nothing is fitted here.  Classes: sessions whose memories have between 2^k and 2^(k+1) notes, every session with its own price and its own needs; the best list has one length per class, in hindsight.
Usage: law_e.py OUT ...       writes data/law_OUT.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

A, S0, Ms = .20, 3., (3e3, 1e4, 3e4, 1e5)
law = lambda q: q / (1 + np.log(q)) if q > 1 else 1.
prior = json.load(open('data/prior.json'))


def cell(t, P, i, M):
    """sessions i: q, whole / best, best length, needs, and the control: q if the switch lay at 50 M / 10,000 notes for everybody"""
    N, p, r = t.N[i], t.p[i], np.sort(np.concatenate([P[j] for j in i])); W, Z = float(np.sum(B * p * N)), M * len(r)
    g = np.unique(np.r_[0, r, N.max()]).astype(int); o = np.argsort(N); Ns = N[o]; cp, cn = np.r_[0, np.cumsum(p[o])], np.r_[0, np.cumsum(p[o] * Ns)]
    a = np.searchsorted(Ns, g); c = B * (cn[a] + g * (cp[-1] - cp[a])) + M * (len(r) - np.searchsorted(r, g, side='right')); j = int(np.argmin(c)); notes = float(np.exp(np.log(N).mean()))
    q, u = W / (A * Z), notes / (50 * M / 1e4); return dict(notes=notes, q=q, seen=W / float(c[j]), law=float(law(q)), control=float(law(u)), K=int(g[j]), needs=len(r), sessions=len(i))


def one_number(t, M):
    K = np.zeros(len(t.N))
    for x in np.unique(t.pro):
        i = np.flatnonzero(t.pro == x); p = np.cumsum(np.r_[S0 * prior['p'], t.p[i]])[:-1]; s = np.cumsum(np.r_[S0 * prior['needs'], t.need[i]])[:-1]; K[i] = np.ceil(A * s * M / (B * p))
    return K


for out in sys.argv[1:]:
    t = Table(out); P = t.places('base'); R = {}
    for g, m in both(t):
        X = R[g] = dict(pooled={}, single={}, bills={})
        for M in Ms:
            L, S = [], []
            for k in range(3, 14):
                i = np.flatnonzero(m & (t.N >= 2 ** k) & (t.N < 2 ** (k + 1)))
                if len(i) >= 20 and t.need[i].sum() >= 300: L.append(cell(t, P, i, M) | dict(projects=len(set(t.pro[i]))))
                for x in np.unique(t.pro[i]):
                    j = i[t.pro[i] == x]
                    if len(j) >= 5 and t.need[j].sum() >= 60: S.append(cell(t, P, j, M) | dict(project=int(x)))
            k = str(int(M)); X['pooled'][k], X['single'][k] = L, S; b = {n: float(t.bill('base', K, M)[m].mean()) for n, K in (('one', one_number(t, M)), ('scaled', max(1, round(50 * M / 1e4))), ('sixty', 60), ('rule', t.rule('base', M, prior)))}; X['bills'][k] = b
            print(out, g, 'M', k, '| notes, q, seen, law:', *[f"{x['notes']:.0f} {x['q']:.2f} {x['seen']:.2f} {x['law']:.2f} |" for x in L], 'bills against the rule:', {a: round(v / b['rule'], 3) for a, v in b.items() if a != 'rule'})
        C = [x for v in X['pooled'].values() for x in v]; e = np.array([x['seen'] / x['law'] for x in C if x['q'] > 1]); low = max([x['seen'] for x in C if x['q'] <= 1], default=None); high = min([x['seen'] for x in C if x['q'] >= 3], default=None)
        S = [x for x in X['single']['10000'] if x['q'] > 1]; s = np.array([x['seen'] / x['law'] for x in S]); al = [x for v in X['single'].values() for x in v]; err = lambda k: float(np.mean([abs(np.log(x['seen'] / x[k])) for x in al])); b = np.mean([v['one'] / v['scaled'] for v in X['bills'].values()])
        ok = {'F1 classes of all projects together, q > 1, four prices: within a factor of 1.25 of the law in at least 80%, median 0.9 to 1.15': ([float(np.mean((e < 1.25) & (e > .8))), float(np.median(e)), len(e)], np.mean((e < 1.25) & (e > .8)) >= .8 and .9 <= np.median(e) <= 1.15),
              'F2 the switch: whole / best at most 1.05 in every class with q <= 1, at least 1.25 in every class with q >= 3': ([low, high], low is not None and high is not None and low <= 1.05 and high >= 1.25),
              'F3 classes inside single projects, q > 1, M = 10,000: at least 80% within a factor of 1.5, median 0.85 to 1.25': ([float(np.mean((s < 1.5) & (s > 1 / 1.5))), float(np.median(s)), len(s)] if len(s) else None, len(s) > 0 and np.mean((s < 1.5) & (s > 1 / 1.5)) >= .8 and .85 <= np.median(s) <= 1.25),
              'F4 all classes inside single projects, four prices: mean |ln(seen / law)| below 0.75 times that of the control (switch at 50 M / 10,000 notes for everybody)': ([err('law'), err('control'), len(al)], len(al) > 0 and err('law') < .75 * err('control')),
              'F5 bills, mean over four prices: one-number list against 50 M / 10,000 lines for everybody: below 1': (float(b), b < 1)}
        X['marks'] = {k: dict(value=v, passed=bool(p)) for k, (v, p) in ok.items()}; print(g, json.dumps(X['marks'], indent=1))
    json.dump(R, open(f'data/law_{out}.json', 'w'), indent=1)
