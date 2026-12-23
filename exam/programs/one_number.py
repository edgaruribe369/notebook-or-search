"""One number instead of a curve (an idea that came after the marks): if every doubling of the list adds the same share of needs, f(u) = A / u, then c K* = A whatever the size of the memory.
A is chosen on the practice projects; the list is K = A s M / (b p) with s and p from the earlier sessions of the project, mixed with three practice sessions as in the sealed rule.   writes data/one_number.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

prior = json.load(open('data/prior.json'))


def lengths(t, M, A, s0=3.):
    K = np.zeros(len(t.N))
    for q in np.unique(t.pro):
        i = np.flatnonzero(t.pro == q); p = np.cumsum(np.r_[s0 * prior['p'], t.p[i]])[:-1]; s = np.cumsum(np.r_[s0 * prior['needs'], t.need[i]])[:-1]; K[i] = A * s * M / (B * p)
    return np.ceil(K)


OUT = {}; Ms = (3e3, 1e4, 3e4, 1e5); As = np.round(np.arange(.04, .61, .02), 2); t = Table('prac_file'); g = both(t)
cost = np.array([[[t.bill('base', lengths(t, M, A), M)[m].mean() for M in Ms] for _, m in g] for A in As]); rel = cost / cost.min(0, keepdims=True)
print('practice: best A per group and price', [[float(As[np.argmin(cost[:, a, b])]) for b in range(len(Ms))] for a in range(len(g))]); A = float(As[np.argmin(rel.mean((1, 2)))]); print('A with the smallest mean excess', A, 'excess', np.round(rel[list(As).index(A)] - 1, 3).tolist())
OUT['A'] = A; OUT['practice'] = dict(best=[[float(As[np.argmin(cost[:, a, b])]) for b in range(len(Ms))] for a in range(len(g))], excess=(rel[list(As).index(A)] - 1).tolist())
for out in ('exam_local', 'exam_cloud'):
    t = Table(out)
    for name, m in both(t):
        OUT[name] = {}
        for M in Ms:
            K = lengths(t, M, A); f = t.bill('base', K, M); r = t.bill('base', t.rule('base', M, prior), M); hind = sum(((t.pro == q) & m).sum() * t.best_fixed('base', M, (t.pro == q) & m)[1] for q in np.unique(t.pro[m])) / m.sum(); all_A = [t.bill('base', lengths(t, M, a), M)[m].mean() for a in As]
            OUT[name][str(int(M))] = dict(one=float(f[m].mean()), rule=float(r[m].mean()), hindsight=float(hind), K=float(np.minimum(K, t.N)[m].mean()), best_A=float(As[int(np.argmin(all_A))]), best_A_bill=float(min(all_A))); print(name, int(M), {k: round(v, 2) for k, v in OUT[name][str(int(M))].items()}, 'against the rule', round(f[m].mean() / r[m].mean(), 3), 'against hindsight', round(f[m].mean() / hind, 3))
json.dump(OUT, open('data/one_number.json', 'w'), indent=1)
