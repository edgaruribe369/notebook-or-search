"""Second exam: the one-number list  K = A s M / (b p),  A = 0.20 from the practice projects, on cloud projects that nobody has counted (marks_e.md).   Usage: exam_e.py OUT      writes data/exam_second_OUT.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both

A, As, Ms, S0 = .20, np.round(np.arange(.04, .61, .02), 2), (3e3, 1e4, 3e4, 1e5), 3.
prior = json.load(open('data/prior.json')); out = sys.argv[1]; t = Table(out); R = dict(A=A)


def lengths(t, M, A):
    """needs per session and price factor: means over the earlier sessions of the project, mixed with three practice sessions (as in the sealed rule)"""
    K = np.zeros(len(t.N))
    for q in np.unique(t.pro):
        i = np.flatnonzero(t.pro == q); p = np.cumsum(np.r_[S0 * prior['p'], t.p[i]])[:-1]; s = np.cumsum(np.r_[S0 * prior['needs'], t.need[i]])[:-1]; K[i] = np.ceil(A * s * M / (B * p))
    return K


def classes(t, e, m, M=1e4):
    """sessions of one project whose sizes lie within a factor of 2: best length in hindsight, only classes in which the whole list is not the best"""
    P, rows = t.places(e), []
    for q in np.unique(t.pro[m]):
        i = np.flatnonzero(m & (t.pro == q) & (t.known if e in TEXT else True))
        if len(i) < 10 or t.need[i].sum() == 0: continue
        c = B * t.p[i].mean() / (t.need[i].mean() * M)
        for k in range(3, 14):
            j = i[(t.N[i] >= 2 ** k) & (t.N[i] < 2 ** (k + 1))]
            if len(j) < 5 or t.need[j].sum() < 60: continue
            N, r = t.N[j], np.concatenate([P[a] for a in j]); K = np.unique(np.round(np.geomspace(1, N.max(), 60)).astype(int)); cost = np.array([c * np.minimum(x, N).mean() + np.mean(r > x) for x in K]); a = int(np.argmin(cost))
            if np.mean(r <= K[a]) < 1: rows.append((int(q), float(np.exp(np.log(N).mean())), int(K[a]), float(c * K[a]), len(r)))
    return rows


def slope(rows, times=1000):
    by = {}
    for q, N, K, *_ in rows: by.setdefault(q, []).append((np.log(N), np.log(K)))
    by = [np.array(v) - np.mean(v, 0) for v in by.values() if len(v) > 1]
    f = lambda L: (lambda v: float(v[:, 0] @ v[:, 1] / (v[:, 0] @ v[:, 0])))(np.concatenate(L)); rng = np.random.default_rng(20261222); D = [f([by[a] for a in rng.integers(0, len(by), len(by))]) for _ in range(times)] if len(by) > 2 else [np.nan]
    return dict(slope=f(by) if by else None, low=float(np.quantile(D, .05)), high=float(np.quantile(D, .95)), projects=len(by), classes=sum(map(len, by)))


for g, m in both(t):
    X = R[g] = dict(sessions=int(m.sum()), projects=len(set(t.pro[m])), needs=int(t.need[m].sum()), needs_per_session=float(t.need[m].mean()), p=float(t.p[m].mean()), notes=float(t.N[m].mean()), known=int((m & t.known).sum())); X['bill'] = {}
    for M in Ms:
        one, rule = t.bill('base', lengths(t, M, A), M), t.bill('base', t.rule('base', M, prior), M); pro = np.unique(t.pro[m]); hind = sum((m & (t.pro == q)).sum() * t.best_fixed('base', M, m & (t.pro == q))[1] for q in pro) / m.sum()
        simple = dict(everything=t.bill('base', 10**9, M), nothing=t.bill('base', 0, M), last20=t.bill('last', 20, M), base20=t.bill('base', 20, M)); fixed = {f'base{k}': float(t.bill('base', k, M)[m].mean()) for k in (50, 100)}; every = [float(t.bill('base', lengths(t, M, a), M)[m].mean()) for a in As]
        b = min(simple, key=lambda k: simple[k][m].mean()); rng = np.random.default_rng(1); sums = np.array([[v[m & (t.pro == q)].sum() for v in (one, rule, simple[b])] for q in pro]); D = np.array([sums[rng.integers(0, len(pro), len(pro))].sum(0) for _ in range(2000)])
        X['bill'][str(int(M))] = dict(one=float(one[m].mean()), rule=float(rule[m].mean()), hindsight=float(hind), K=float(np.minimum(lengths(t, M, A), t.N)[m].mean()), **{k: float(v[m].mean()) for k, v in simple.items()}, **fixed, best_simple=b, best_A=float(As[int(np.argmin(every))]), best_A_bill=min(every),
                                      to_rule=float(one[m].sum() / rule[m].sum()), to_rule_range=[float(x) for x in np.quantile(D[:, 0] / D[:, 1], (.05, .95))], to_simple=float(one[m].sum() / simple[b][m].sum()), to_simple_range=[float(x) for x in np.quantile(D[:, 0] / D[:, 2], (.05, .95))], to_hindsight=float(one[m].mean() / hind))
    C = classes(t, 'base', m); X['slope'] = slope(C); v = [c for *_, c, _ in C]; X['share'] = dict(classes=len(v), quantiles=[float(a) for a in np.quantile(v, (.1, .25, .5, .75, .9))]) if v else None
    for e in ('words', 'base'):
        k = m & (t.known if e in TEXT else True) & (t.N >= 20); i = np.flatnonzero(k); r, n = np.concatenate([t.places(e)[j] for j in i]), np.repeat(t.N[i], [len(t.places(e)[j]) for j in i]); X['end_' + e] = end_share(r, n)
    x = X['bill']; ok = {'E1 one number against the learning rule, M = 10,000: at most 1.03': (x['10000']['to_rule'], x['10000']['to_rule'] <= 1.03), 'E2 the same at 3,000, 30,000, 100,000: at most 1.06 each': ([x[k]['to_rule'] for k in ('3000', '30000', '100000')], max(x[k]['to_rule'] for k in ('3000', '30000', '100000')) <= 1.06),
                         'E3 against the best of four simple lists, M = 10,000: below 1, the whole 90% range too': ([x['10000']['to_simple']] + x['10000']['to_simple_range'], x['10000']['to_simple_range'][1] < 1), 'E4 best A in hindsight at M = 10,000: between 0.12 and 0.30': (x['10000']['best_A'], .12 <= x['10000']['best_A'] <= .30),
                         'E5 slope of the best length inside single projects: below 0.5, the whole 90% range too': ([X['slope']['slope'], X['slope']['low'], X['slope']['high']], X['slope']['slope'] is not None and X['slope']['high'] < .5), 'E6 headlines of the best list, median share c K*: between 0.14 and 0.28': (X['share'] and X['share']['quantiles'][2], bool(X['share']) and .14 <= X['share']['quantiles'][2] <= .28),
                         'E7 end shares again: words at least 0.50, base at most 0.35': ([X['end_words'], X['end_base']], X['end_words'] >= .5 and X['end_base'] <= .35)}
    X['marks'] = {k: dict(value=v, passed=bool(p)) for k, (v, p) in ok.items()}; print(g, json.dumps(X, indent=1))
json.dump(R, open(f'data/exam_second_{out}.json', 'w'), indent=1)
