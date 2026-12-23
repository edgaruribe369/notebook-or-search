"""Bills of simple and of calculated lists, per session, in tokens of fresh input:   bill = b p_j K_j + M (needed notes behind place K_j),   p_j = w + r (T_j - 1).
A rule sees only sessions of its project that started earlier, and the practice projects (data/prior.json).
Usage: policy.py prior OUT            the practice projects' places, needs and prices -> data/prior.json
       policy.py OUT ENGINES M [b]    prints one table per price of a miss"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from shares import load, end_share

W, RD, B = 1.25, .1, 20.
TEXT = ('words', 'static', 'like', 'fusion')                       # engines that need the first message


class Table:
    """needs and sessions of one OUT file, sorted by project and start; sessions without notes are left out"""
    def __init__(t, out, sets=None):
        n, s, t.names = load(out); keep = np.isin(s['set'], [t.names.index(x) for x in sets]) if sets else np.ones(len(s['set']), bool)
        o = np.lexsort((s['session'], s['project'], s['set'])); o = o[keep[o] & (s['N'][o] > 0)]
        t.s = {k: v[o] for k, v in s.items()}; key = lambda d: d['set'].astype(np.int64) * 10**9 + d['project'].astype(np.int64) * 10**5 + d['session'].astype(np.int64)
        ks, kn = key(t.s), key(n); a = np.argsort(kn, kind='stable'); kn = kn[a]; t.n = {k: v[a] for k, v in n.items()}
        t.lo, t.hi = np.searchsorted(kn, ks), np.searchsorted(kn, ks, side='right'); t.N = t.s['N'].astype(int); t.p = W + RD * (np.maximum(t.s['T'], 1) - 1)
        t.pro = t.s['set'].astype(int) * 1000 + t.s['project'].astype(int); t.known = t.s['chars'] > 0; t.cache = {}; t.need = (t.hi - t.lo).astype(float)
        Z = np.load(f'data/{out}.npz'); A = Z['odds_of']
        if len(A):
            ka = A[:, 0].astype(np.int64) * 10**9 + A[:, 1] * 10**5 + A[:, 2]; cut = np.r_[0, np.cumsum(A[:, 3])]; v = Z['odds']; at = {int(k): i for i, k in enumerate(ka)}; t.odds = [v[cut[at[int(k)]]:cut[at[int(k)] + 1]] for k in ks]

    def places(t, e):
        if e not in t.cache: v = t.n[e]; t.cache[e] = [v[a:b] for a, b in zip(t.lo, t.hi)]
        return t.cache[e]

    def bill(t, e, K, M, b=B):
        K = np.minimum(np.broadcast_to(K, t.N.shape), t.N); return b * t.p * K + M * np.array([np.sum(r > k) for r, k in zip(t.places(e), K)])

    def best_fixed(t, e, M, m, b=B):
        """best single K for the sessions m in hindsight, and its mean bill"""
        i = np.flatnonzero(m); r = np.sort(np.concatenate([t.places(e)[j] for j in i])); N, p = t.N[i], t.p[i]; g = np.unique(np.r_[0, r, N.max()]).astype(int); o = np.argsort(N); Ns = N[o]; cp, cn = np.r_[0, np.cumsum(p[o])], np.r_[0, np.cumsum(p[o] * Ns)]
        a = np.searchsorted(Ns, g); c = b * (cn[a] + g * (cp[-1] - cp[a])) + M * (len(r) - np.searchsorted(r, g, side='right')); j = int(np.argmin(c)); return int(g[j]), float(c[j]) / len(i)

    def rule(t, e, M, prior, b=B, n0=20., s0=3., usable=None):
        """K = N x with the x that makes  b p s_0/s N x - M F(x)  smallest. F = places (as shares of the memory) of the needs of earlier sessions, mixed with n0 needs of the practice projects;
        p and needs per session = means over earlier sessions, mixed with s0 sessions of the practice projects"""
        K = np.zeros(len(t.N), int); P = t.places(e); u0 = np.array(prior['u'][e]); usable = np.ones(len(K), bool) if usable is None else usable
        for q in np.unique(t.pro):
            u, seen, ps, ns = [u0], s0, s0 * prior['p'], s0 * prior['needs']; w = [np.full(len(u0), n0 / len(u0))]
            for i in np.flatnonzero(t.pro == q):
                x, v, N = np.concatenate(u), np.concatenate(w), t.N[i]; o = np.argsort(x); x, F = x[o], np.cumsum(v[o]); F /= F[-1]; c = b * ps / (ns * M)             # price of a headline in misses per need
                a = c * N * x - F; j = int(np.argmin(a)); K[i] = 0 if min(a[j], c * N - 1) >= 0 else N if c * N - 1 <= a[j] else int(np.ceil(x[j] * N))
                if usable[i]: u.append(P[i] / N); w.append(np.ones(len(P[i]))); seen += 1; ps += t.p[i]; ns += len(P[i])
        return np.minimum(K, t.N)

    def price(t, prior, s0=3.):
        """expected price factor of every session from the earlier ones"""
        out = np.zeros(len(t.N))
        for q in np.unique(t.pro):
            i = np.flatnonzero(t.pro == q); c = np.cumsum(np.r_[s0 * prior['p'], t.p[i]])[:-1]; out[i] = c / (s0 + np.arange(len(i)))
        return out

    def threshold(t, M, prior, b=B):
        """show every note whose learned chance is above b p / M"""
        q = b * t.price(prior) / M; lim = np.where(q < 1, np.log(np.maximum(q, 1e-12) / np.maximum(1 - q, 1e-12)), np.inf); return np.array([int(np.sum(o > l)) for o, l in zip(t.odds, lim)])


def make_prior(out):
    t = Table(out); names = [e for e in ('words', 'static', 'like', 'last', 'times', 'base', 'fusion', 'chance') if t.n[e].any()]; g = np.isin(t.pro, np.unique(t.pro)); u = {}
    for e in names:
        # every project weighs the same
        m = t.known if e in TEXT else np.ones(len(t.N), bool); x, w = [], []
        for q in np.unique(t.pro):
            i = np.flatnonzero((t.pro == q) & m); a = np.concatenate([t.places(e)[j] / t.N[j] for j in i]) if len(i) else np.zeros(0)
            if len(a): x.append(a); w.append(np.full(len(a), 1 / len(a)))
        x, w = np.concatenate(x), np.concatenate(w); o = np.argsort(x); F = np.cumsum(w[o]) / w.sum(); u[e] = [float(x[o][min(np.searchsorted(F, a), len(o) - 1)]) for a in (np.arange(200) + .5) / 200]
    per = [(t.p[t.pro == q].mean(), t.need[t.pro == q].mean()) for q in np.unique(t.pro)]
    json.dump(dict(u=u, p=float(np.mean([a for a, _ in per])), needs=float(np.mean([a for _, a in per]))), open('data/prior.json', 'w')); print('prior: price factor', np.mean([a for a, _ in per]), 'needs per session', np.mean([a for _, a in per]), 'projects', len(per))


def groups(t):
    al = np.array([x.startswith('al') for x in t.names]); g = [(x, t.s['set'] == a) for a, x in enumerate(t.names) if not al[a]]
    pi = np.isin(t.s['set'], np.flatnonzero(~al)); return g + ([('all local projects', pi)] if pi.any() and len(g) > 1 else []) + ([('cloud projects', ~pi)] if al.any() else [])


if __name__ == '__main__':
    if sys.argv[1] == 'prior': make_prior(sys.argv[2]); sys.exit()
    out, eng = sys.argv[1], sys.argv[2].split(','); Ms = [float(x) for x in sys.argv[3].split(',')]; b = float(sys.argv[4]) if len(sys.argv) > 4 else B; t = Table(out); prior = json.load(open('data/prior.json'))
    for M in Ms:
        for name, g in groups(t):
            for what, m in (('all sessions', g), ('first message known', g & t.known)):
                k = m.sum(); E = [e for e in eng if what != 'all sessions' or e not in TEXT]
                if not k or (what == 'first message known' and k == g.sum() and 0): continue
                s = t.need[m].mean(); c = b * t.p[m].mean() / (M * s)
                print(f'M {M:.0f} b {b:.0f} {name}, {what}: {k} sessions, {len(set(t.pro[m]))} projects, needs per session {s:.2f}, mean p {t.p[m].mean():.2f}, 1/c = {1 / c:.0f} notes; mean N {t.N[m].mean():.0f}; everything {t.bill(E[0], 10**9, M, b)[m].mean():.0f}, nothing {t.bill(E[0], 0, M, b)[m].mean():.0f}')
                for e in E:
                    pk = [(np.sum(m & (t.pro == q)), t.best_fixed(e, M, m & (t.pro == q), b)[1]) for q in np.unique(t.pro[m])]; bf = sum(a * x for a, x in pk) / k; one = t.best_fixed(e, M, m, b); R = t.rule(e, M, prior, b, usable=t.known if e in TEXT else None)
                    print(f'   {e:7s} K=5 {t.bill(e, 5, M, b)[m].mean():6.0f}  K=20 {t.bill(e, 20, M, b)[m].mean():6.0f}  K=50 {t.bill(e, 50, M, b)[m].mean():6.0f}  K=100 {t.bill(e, 100, M, b)[m].mean():6.0f} | best one K {one[0]:5d} {one[1]:6.0f} | best K per project {bf:6.0f} | rule {t.bill(e, R, M, b)[m].mean():6.0f} (mean K {R[m].mean():.0f})' + (f' | threshold {t.bill(e, t.threshold(M, prior, b), M, b)[m].mean():6.0f} (mean K {t.threshold(M, prior, b)[m].mean():.0f})' if e == 'chance' else ''))
