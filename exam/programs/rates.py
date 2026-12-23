"""A for every project: the share of the needs that a list sorted by past use (base) finds in addition when it gets longer by the factor e.   Usage: rates.py OUT ...
A = (share of needs at places above K1 and up to K2) / ln(K2 / K1), K1 = 16, K2 = the largest of 32, 64, 128, 256 for which sessions that start with at least 2 K2 notes hold 100 needs or more.
90% range: sessions of the project drawn again.   writes data/rates.json, public/results/projects.csv, public/results/doublings.csv   (looked at afterwards, no mark)"""
import csv, json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

M, K1 = 1e4, 16; rows, pool, rng = [], [], np.random.default_rng(20261223)
for out in sys.argv[1:]:
    t = Table(out); P = t.places('base')
    for g, m in both(t):
        name = {'exam_e': 'cloud, second exam', 'prac_file': f'{g}, practice'}.get(out, g)
        for q in np.unique(t.pro[m]):
            i = np.flatnonzero(m & (t.pro == q)); s, p, n = t.need[i].mean(), t.p[i].mean(), int(t.need[i].sum())
            if n == 0: continue
            c = B * p / (s * M); K, bill = t.best_fixed('base', M, t.pro == q); r = dict(group=name, set=t.names[int(q) // 1000], project=int(q) % 1000, sessions=len(i), needs=n, needs_per_session=round(float(s), 3), price_factor=round(float(p), 3), notes=int(t.N[i].max()), predicted_length=round(.2 / c, 1), best_length=int(min(K, t.N[i].max())), gain_per_e='', low='', high='', list_to='', needs_counted='')
            for K2 in (256, 128, 64, 32):
                j = i[t.N[i] >= 2 * K2]
                if t.need[j].sum() >= 100: break
            else: j = []
            if len(j):
                a = np.array([(np.sum((P[x] > K1) & (P[x] <= K2)), len(P[x])) for x in j], float); D = a[rng.integers(0, len(a), (1000, len(a)))].sum(1); f = lambda v: v[..., 0] / np.maximum(v[..., 1], 1) / np.log(K2 / K1)
                r |= dict(gain_per_e=round(float(f(a.sum(0))), 3), low=round(float(np.quantile(f(D), .05)), 3), high=round(float(np.quantile(f(D), .95)), 3), list_to=K2, needs_counted=int(a[:, 1].sum()))
            rows.append(r)
        for a in range(0, 11):
            K = 2 ** a; i = np.flatnonzero(m & (t.N >= 4 * K))
            if t.need[i].sum() < 300: continue
            r = np.concatenate([P[j] for j in i]); pool.append(dict(group=name, first=K, found=round(float(np.mean(r <= K)), 4), found_by_doubling=round(float(np.mean((r > K) & (r <= 2 * K))), 4), needs=len(r), projects=len(set(t.pro[i]))))
for f, L in (('projects', rows), ('doublings', pool)):
    w = csv.DictWriter(open(f'public/results/{f}.csv', 'w', newline=''), list(L[0]), lineterminator='\n'); w.writeheader(); w.writerows(L)
OUT = {}
for g in dict.fromkeys(r['group'] for r in rows):
    v = np.array([r['gain_per_e'] for r in rows if r['group'] == g and r['gain_per_e'] != '']); s = np.array([r['needs_per_session'] for r in rows if r['group'] == g]); p = np.array([r['price_factor'] for r in rows if r['group'] == g])
    OUT[g] = dict(projects=len(s), with_A=len(v), A=[float(x) for x in np.quantile(v, (0, .1, .25, .5, .75, .9, 1))] if len(v) else None, needs=[float(x) for x in np.quantile(s, (0, .1, .25, .5, .75, .9, 1))], price=[float(x) for x in np.quantile(p, (0, .1, .25, .5, .75, .9, 1))]); print(g, {a: b if isinstance(b, int) or b is None else [round(x, 3) for x in b] for a, b in OUT[g].items()})
    big = [r for r in rows if r['group'] == g and r['gain_per_e'] != '']
    if len(big) > 5: x = np.log([r['needs_counted'] for r in big]); y = np.array([r['gain_per_e'] for r in big]); z = np.log([r['needs_per_session'] for r in big]); w = np.log([r['notes'] for r in big]); print('   correlation of A with ln needs counted, ln needs per session, ln notes', [round(float(np.corrcoef(a, y)[0, 1]), 2) for a in (x, z, w)], 'ranges that contain 0.2:', round(float(np.mean([r['low'] <= .2 <= r['high'] for r in big])), 2))
json.dump(OUT, open('data/rates.json', 'w'), indent=1)
