"""Looked at afterwards: can a project trust its own log?   Length chosen on the first n (or on n random) needs of a project, bill on the later sessions (or on the other ones), against the best length there; the one-number list and 60 lines for comparison. M = 10,000.   data/few_needs.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
A, S0, M = .20, 3., 1e4
prior = json.load(open('data/prior.json')); R = {}


def bill(N, p, P, K): K = np.minimum(K, N); return float(np.sum(B * p * K) + M * sum(np.sum(r > k) for r, k in zip(P, K)))


def best(N, p, P):
    r = np.sort(np.concatenate(P)) if len(P) else np.zeros(0); g = np.unique(np.r_[0, r, N.max()]).astype(int); c = [bill(N, p, P, np.full(len(N), k)) for k in g]; return int(g[int(np.argmin(c))])


rng = np.random.default_rng(8); rows = {n: {k: [] for k in ('first', 'random', 'one', 'sixty', 'factor first', 'factor random')} for n in (36, 100)}
for out in ('exam_local', 'exam_cloud'):
    t = Table(out); P = t.places('base')
    for q in np.unique(t.pro):
        i = np.flatnonzero((t.pro == q) & (t.N >= 20)); k = np.cumsum(t.need[i])
        if len(i) < 10 or k[-1] < 250: continue
        for n in rows:
            a = int(np.searchsorted(k, n)) + 1; late = i[a:]
            if t.need[late].sum() < 100: continue
            f = lambda j: (t.N[j], t.p[j], [P[x] for x in j]); early = i[:a]; K0 = best(*f(early)); Z = f(late); top = best(*Z); b = bill(*Z, np.full(len(late), top))
            s, p = (S0 * prior['needs'] + t.need[early].sum()), (S0 * prior['p'] + t.p[early].sum()); K1 = int(np.ceil(A * s * M / (B * p))); x = rows[n]
            x['first'].append(bill(*Z, np.full(len(late), K0)) / b); x['one'].append(bill(*Z, np.full(len(late), K1)) / b); x['sixty'].append(bill(*Z, np.full(len(late), 60)) / b); x['factor first'].append(max(K0, 1) / max(top, 1))
            j = rng.permutation(late); c = int(np.searchsorted(np.cumsum(t.need[j]), n)) + 1; K2 = best(*f(np.sort(j[:c]))); x['random'].append(bill(*Z, np.full(len(late), K2)) / b); x['factor random'].append(max(K2, 1) / max(top, 1))
for n, x in rows.items(): R[str(n)] = dict(projects=len(x['first'])) | {k: [float(np.median(v)), float(np.quantile(v, .9))] for k, v in x.items() if 'factor' not in k} | {k: float(np.mean((np.array(x[k]) <= 2) & (np.array(x[k]) >= .5))) for k in x if 'factor' in k}
print(json.dumps(R, indent=1)); json.dump(R, open('data/few_needs.json', 'w'), indent=1)
