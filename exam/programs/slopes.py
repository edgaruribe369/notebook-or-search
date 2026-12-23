"""Best length against size INSIDE single projects (looked at after the marks): sessions of one project in classes whose sizes differ by a factor of 2; best length of each class in hindsight;
slope of ln K* on ln N with one constant per project; range: projects drawn again.   writes data/slopes.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *

R, rng = {}, np.random.default_rng(20261222); rows = []
for out in ('exam_local', 'exam_cloud'):
    t = Table(out)
    for e in ('base', 'last', 'words'):
        P = t.places(e)
        for q in np.unique(t.pro):
            i = np.flatnonzero((t.pro == q) & (t.known if e in TEXT else True)); s, p = t.need[i].mean() if len(i) else 0, t.p[i].mean() if len(i) else 0
            if len(i) < 10 or s == 0: continue
            c = B * p / (s * 1e4)
            for k in range(3, 14):
                j = i[(t.N[i] >= 2 ** k) & (t.N[i] < 2 ** (k + 1))]
                if len(j) < 5 or t.need[j].sum() < 60: continue
                N, r = t.N[j], np.concatenate([P[a] for a in j]); K = np.unique(np.round(np.geomspace(1, N.max(), 60)).astype(int)); cost = np.array([c * np.minimum(x, N).mean() + np.mean(r > x) for x in K]); a = int(np.argmin(cost))
                rows.append((e, out[5:], int(q), float(np.exp(np.log(N).mean())), int(K[a]), float(np.mean(r <= K[a])), len(r), c))
for e in ('base', 'last', 'words'):
    for g in ('local', 'cloud', 'both'):
        X = [x for x in rows if x[0] == e and (g == 'both' or x[1] == g)]
        def slope(X, beyond):
            by = {}
            for x in X:
                if not beyond or x[5] < 1: by.setdefault(x[2], []).append((np.log(x[3]), np.log(x[4])))
            by = [np.array(v) for v in by.values() if len(v) > 1]
            if not by: return None, 0, 0, []
            u = np.concatenate([v[:, 0] - v[:, 0].mean() for v in by]); w = np.concatenate([v[:, 1] - v[:, 1].mean() for v in by]); return float(u @ w / (u @ u)), len(by), len(u), by
        s, n, m, by = slope(X, True)
        if s is None or n < 3: continue
        D = []
        for _ in range(1000):
            b = [by[a] for a in rng.integers(0, n, n)]; u = np.concatenate([v[:, 0] - v[:, 0].mean() for v in b]); w = np.concatenate([v[:, 1] - v[:, 1].mean() for v in b]); D.append(u @ w / (u @ u))
        K = [x[4] for x in X if x[5] < 1]; R[f'{e} {g}'] = dict(slope=s, low=float(np.quantile(D, .05)), high=float(np.quantile(D, .95)), projects=n, classes=m, K=[float(v) for v in np.quantile(K, (.1, .25, .5, .75, .9))], grow=float(np.mean([v[-1, 0] - v[0, 0] for v in by]))); print(e, g, {a: (np.round(b, 2).tolist() if not isinstance(b, int) else b) for a, b in R[f'{e} {g}'].items()})
json.dump(R, open('data/slopes.json', 'w'), indent=1)
for e in ('base', 'last', 'words'):                          # the headline bill of the best list as a share of the price of knowing nothing: c K*
    v = np.array([x[7] * x[4] for x in rows if x[0] == e and x[5] < 1]); print(e, 'c K* of', len(v), 'classes: 10, 25, 50, 75, 90%', np.round(np.quantile(v, (.1, .25, .5, .75, .9)), 3).tolist()); R[f'{e} share'] = [float(a) for a in np.quantile(v, (.1, .25, .5, .75, .9))]
json.dump(R, open('data/slopes.json', 'w'), indent=1)
