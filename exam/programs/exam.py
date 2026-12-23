"""Counts the marks of marks.md.   exam.py sessions OUT | later NAME ... | libraries PART        writes data/exam_sessions.json, data/exam_later.json, data/exam_libraries.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import Table, TEXT, groups, B
from shares import end_share

MISS = (3000., 1e4, 3e4, 1e5)
rng = np.random.default_rng(20261222)


def both(t):
    al = np.isin(t.s['set'], [i for i, x in enumerate(t.names) if x.startswith('al')]); return [(n, g) for n, g in (('local', ~al), ('cloud', al)) if g.any()]


def pooled(t, e, m):
    """places and memory sizes of all needs of the sessions m with at least 20 notes"""
    i = np.flatnonzero(m & (t.N >= 20)); P = t.places(e); return np.concatenate([P[j] for j in i] or [np.zeros(0)]), np.concatenate([np.full(len(P[j]), t.N[j]) for j in i] or [np.zeros(0)]), np.concatenate([np.full(len(P[j]), j) for j in i] or [np.zeros(0)]).astype(int)


def share(t, e, m, by, times=400):
    r, N, j = pooled(t, e, m)
    if len(r) < 20: return None
    g = by[j]; ids = np.unique(g); at = {a: np.flatnonzero(g == a) for a in ids}; v = []
    for _ in range(times): i = np.concatenate([at[a] for a in rng.choice(ids, len(ids))]); v.append(end_share(r[i], N[i]))
    return dict(value=end_share(r, N), low=float(np.quantile(v, .05)), high=float(np.quantile(v, .95)), needs=len(r), hits={k: float(np.mean(r <= k)) for k in (1, 5, 10, 20, 50, 100)}, last_half=float(np.mean((r - .5) / N > .5) / .5), last_quarter=float(np.mean((r - .5) / N > .75) / .25), last_tenth=float(np.mean((r - .5) / N > .9) / .1))


def sessions(out):
    t = Table(out); prior = json.load(open('data/prior.json')); R = {}; every = [e for e in ('words', 'static', 'like', 'last', 'times', 'base', 'fusion', 'chance') if t.n[e].any()]; order = np.arange(len(t.N))
    for g, m in both(t):
        d = R[g] = dict(sessions=int(m.sum()), projects=len(set(t.pro[m])), known=int((m & t.known).sum()), needs_per_session=float(t.need[m].mean()), p=float(t.p[m].mean()), notes=float(t.N[m].mean()), notes_max=int(t.N[m].max()), calls=float(t.s['T'][m].mean()))
        by = order if g == 'local' else t.pro
        d['end'] = {e: share(t, e, m & t.known, by) for e in every}; d['end_all'] = {e: share(t, e, m, by) for e in every if e not in TEXT}
        d['bins'] = {e: {f'{a}-{b}': (lambda x: None if len(x[0]) < 50 else dict(value=end_share(x[0], x[1]), needs=len(x[0])))(pooled(t, e, m & (t.N >= a) & (t.N < b) & (t.known if e in TEXT else True))) for a, b in ((20, 50), (50, 150), (150, 300), (50, 300), (300, 1000), (300, 10**6), (1000, 10**6))} for e in every}
        d['bill'] = {}; pros = np.unique(t.pro[m])
        for M in MISS:
            x = d['bill'][str(int(M))] = dict(everything=t.bill('base', 10**9, M)[m].mean(), nothing=t.bill('base', 0, M)[m].mean(), last20=t.bill('last', 20, M)[m].mean())
            for K in (5, 10, 20, 50, 100, 200): x[f'base{K}'] = t.bill('base', K, M)[m].mean()
            for e in ('last', 'times', 'base'): k = t.rule(e, M, prior); x['rule_' + e] = t.bill(e, k, M)[m].mean(); x['K_' + e] = float(k[m].mean())
            x['hindsight_base'] = sum((m & (t.pro == q)).sum() * t.best_fixed('base', M, m & (t.pro == q))[1] for q in pros) / m.sum(); x['one_K'], x['one_K_bill'] = t.best_fixed('base', M, m)
            if 'chance' in every: k = t.threshold(M, prior); x['threshold'] = t.bill('chance', k, M)[m].mean(); x['K_threshold'] = float(k[m].mean()); k = t.rule('chance', M, prior); x['rule_chance'] = t.bill('chance', k, M)[m].mean()
            a = t.bill('base', t.rule('base', M, prior), M); s = {z: t.bill(*y, M) for z, y in dict(everything=('base', 10**9), nothing=('base', 0), base20=('base', 20), last20=('last', 20)).items()}; x['cheapest_simple'] = min(s, key=lambda z: s[z][m].mean()); f = s[x['cheapest_simple']]
            ids = np.unique(by[m]); at = [np.flatnonzero(m & (by == q)) for q in ids]; v = []
            for _ in range(400): i = np.concatenate([at[j] for j in rng.integers(len(ids), size=len(ids))]); v.append(a[i].mean() / f[i].mean())
            x['ratio'] = float(a[m].mean() / f[m].mean()); x['ratio_low'], x['ratio_high'] = map(float, np.quantile(v, (.05, .95)))
            k = m & t.known; x['known'] = {('rule_' + e): t.bill(e, t.rule(e, M, prior, usable=t.known), M)[k].mean() for e in every} | dict(everything=t.bill('base', 10**9, M)[k].mean(), nothing=t.bill('base', 0, M)[k].mean(), base20=t.bill('base', 20, M)[k].mean(), words20=t.bill('words', 20, M)[k].mean(), fusion20=t.bill('fusion', 20, M)[k].mean())
        d['per_project'] = [dict(project=int(q), sessions=int((m & (t.pro == q)).sum()), notes=int(t.N[m & (t.pro == q)].max()), needs=int(t.need[m & (t.pro == q)].sum()), p=float(t.p[m & (t.pro == q)].mean()), **{f'end_{e}': (lambda x: None if len(x[0]) < 50 else end_share(x[0], x[1]))(pooled(t, e, m & (t.pro == q) & (t.known if e in TEXT else True))) for e in ('words', 'base')}) for q in pros]
    f = lambda x: {k: f(v) for k, v in x.items()} if isinstance(x, dict) else [f(v) for v in x] if isinstance(x, list) else float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else x
    R = f(R); G = list(R); marks = {}
    marks['1 search at the start is blind (>= .5)'] = {g: R[g]['end']['words']['value'] for g in G}
    marks['2 history sees more (<= .35)'] = {g: R[g]['end_all']['base']['value'] for g in G}
    marks['4 end share of words, 50-300 notes against more than 300 (ratio within 1/1.5 and 1.5)'] = {g: (lambda a, b: None if not a or not b else b['value'] / a['value'])(R[g]['bins']['words']['50-300'], R[g]['bins']['words']['300-1000000']) for g in G}
    marks['5 rule against the cheapest simple list, M = 10,000 (< 1)'] = {g: R[g]['bill']['10000']['ratio'] for g in G}
    marks['6 the same at 3,000, 30,000 and 100,000 (5 of 6 below 1, none above 1.05)'] = {g: [R[g]['bill'][str(int(M))]['ratio'] for M in MISS if M != 1e4] for g in G}
    marks['7 rule against the best single K per project in hindsight (<= 1.10)'] = {g: R[g]['bill']['10000']['rule_base'] / R[g]['bill']['10000']['hindsight_base'] for g in G}
    if 'chance' in every: marks['8 learned chance with the threshold against the rule with base'] = {g: R[g]['bill']['10000']['threshold'] / R[g]['bill']['10000']['rule_base'] for g in G}
    R['marks'] = marks; json.dump(R, open(f'data/exam_sessions_{out}.json', 'w'), indent=1); print(json.dumps(marks, indent=1))


def later(names):
    R = {}
    for part in ('all', 'hidden'):
        A = []
        for n in names: x = np.load(f'data/later_{n}.npz')['rows']; A.append(np.c_[x[x[:, 7] == 0] if part == 'hidden' else x, np.full((len(x[x[:, 7] == 0]) if part == 'hidden' else len(x)), len(A))])
        x = np.concatenate(A); g = x[:, -1] * 10**5 + x[:, 0]; ids = np.unique(g); at = {a: np.flatnonzero(g == a) for a in ids}; d = R[part] = dict(needs=len(x), sessions=len(ids))
        for e, c in (('words start', 3), ('static start', 4), ('words later', 5), ('static later', 6)):
            v = [];
            for _ in range(400): i = np.concatenate([at[a] for a in rng.choice(ids, len(ids))]); v.append(end_share(x[i, c], x[i, 1]))
            d[e] = dict(value=end_share(x[:, c], x[:, 1]), low=float(np.quantile(v, .05)), high=float(np.quantile(v, .95)), hits={k: float(np.mean(x[:, c] <= k)) for k in (1, 5, 10, 20, 50)})
    print('3 the same needs asked later (words, at most half):', R['all']['words later']['value'], 'against', R['all']['words start']['value'], 'ratio', R['all']['words later']['value'] / R['all']['words start']['value']); json.dump(R, open('data/exam_later_' + ('practice' if 'prac_mono' in names else 'exam') + '.json', 'w'), indent=1)


def libraries(part):
    R = json.load(open(f'data/libraries_{part}.json')); full = {k: v for k, v in R.items() if v['end'] is not None}; e = np.array([v['end'] for v in full.values()])
    rows = [(k, c, x) for k, v in R.items() for c, x in v['price'].items() if v['end'] is not None or x['K'] <= v['depth'] / 2]
    fc = np.array([x['forecast_cost'] / x['cost'] for _, _, x in rows]); un = np.array([x['half_cost'] / x['cost'] for _, _, x in rows]); k20 = np.array([x['K20'] / x['cost'] for _, _, x in rows]); gr = np.array([x['K'] / max(x['half'], .5) for _, _, x in rows if x['K'] >= 5])
    sl = np.array([x['gain'] / np.log(2) / float(c) / x['K'] for _, c, x in rows if x['K'] >= 5])
    m = {'9 end share (90% of the pairs at most .10, median at most .04)': [float(np.mean(e <= .1)), float(np.median(e)), float(e.max()), len(e)], '10 forecast from half (95% of the cases at most 1.05, mean at most 1.02)': [float(np.mean(fc <= 1.05)), float(fc.mean()), float(fc.max()), len(fc)],
         '11 list of the whole library / list of a random half (median at most 1.5, 90% below 2)': [float(np.median(gr)), float(np.mean(gr < 2)), len(gr)], '12 slope rule (80% within a factor of 1.5)': [float(np.mean((sl < 1.5) & (sl > 1 / 1.5))), float(np.median(sl)), len(sl)],
         '13 K = 20 (mean at least 1.15)': [float(k20.mean()), float(k20.max())], 'unchanged list of the half (no mark)': [float(un.mean()), float(un.max())]}
    json.dump(m, open(f'data/exam_libraries_{part}.json', 'w'), indent=1); print(json.dumps(m, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'sessions': sessions(sys.argv[2])
    elif sys.argv[1] == 'later': later(sys.argv[2:])
    else: libraries(sys.argv[2])
