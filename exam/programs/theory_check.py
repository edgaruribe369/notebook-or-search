"""Hunts for counterexamples to every statement of the paper, most of them in exact arithmetic. Writes data/theory_check.json.
A list of N headlines, K of them shown: cost in misses = c K + share of needs behind place K, with c = b p / (s M)."""
import itertools, json, math, os, random, sys, time
from fractions import Fraction as Fr
import numpy as np
from math import comb

R = {}
t0 = time.time()


def costs(behind_or_places, N, c):
    """cost of showing K = 0..N headlines, for a list of places (1..N) with weights"""
    n = sum(w for _, w in behind_or_places)
    return [c * K + Fr(sum(w for r, w in behind_or_places if r > K), n) for K in range(N + 1)]


# 1. One switch. Questions are sequences of "ahead" (1) / "behind" (0) for every note that is added after the needed one. ALL pairs and triples of such sequences.
def one_switch():
    runs = bad = 0
    for L, q in ((7, 1), (6, 2), (4, 3)):
        for qs in itertools.combinations_with_replacement(range(2 ** L), q):
            places = []                                       # places[m][i]: place of the needed note among 1 + m notes
            for m in range(L + 1):
                places.append([1 + bin(x & ((1 << m) - 1)).count('1') for x in qs])
            for c in [Fr(a, 12 * q) for a in range(1, 12 * q + 1)]:
                best = []
                for m in range(L + 1):
                    N = m + 1; C = costs([(r, 1) for r in places[m]], N, c)
                    best.append(C[N] <= min(C))
                    # part (a): the same through the tail
                    D = [Fr(sum(N - r < j for r in places[m]), q) for j in range(1, N + 1)]
                    assert best[-1] == all(D[j - 1] >= c * j for j in range(1, N + 1))
                runs += 1
                bad += any(b and not a for a, b in zip(best, best[1:]))
                k = sum(best)
                assert k <= 1 / c
    return dict(runs=runs, violations=bad)


# 2. Independent notes: share of the others ahead of the needed one is U. Bounds floor(phi/c) <= N* <= 1/c, and the last place alone for a falling density
def tail(N, j, us):
    """chance that the needed note is among the last j of N, U = u with weight w"""
    return sum(w * sum(comb(N - 1, i) * (1 - u) ** i * u ** (N - 1 - i) for i in range(j)) for u, w in us)


def independent(trials=300, top=30):
    rnd = random.Random(1); bad = 0; worst = 9
    for _ in range(trials):
        k = rnd.randint(1, 5); us = [Fr(rnd.randint(0, 20), 20) for _ in range(k)]; w = [rnd.randint(1, 9) for _ in us]; s = sum(w); us = [(u, Fr(a, s)) for u, a in zip(us, w)]
        h = Fr(rnd.randint(0, 10), 10)                         # plus a blind share with a uniform place
        c = Fr(1, rnd.randint(3, 60))
        def D(N, j): return h * Fr(j, N) + (1 - h) * tail(N, j, us)
        ok = [all(D(N, j) >= c * j for j in range(1, N + 1)) for N in range(1, top + 1)]
        star = sum(ok); bad += any(b and not a for a, b in zip(ok, ok[1:]))
        # end share phi = smallest value of P(U >= 1 - y) / y; the smallest values lie just before the jumps
        ys = sorted({1 - u for u, _ in us} | {Fr(1)})
        phi = min([(h * y + (1 - h) * sum(w for u, w in us if 1 - u < y)) / y for y in ys if y > 0] + [Fr(1)])
        low = math.floor(phi / c)
        bad += star < min(low, top); bad += star > 1 / c
        if low and star < top: worst = min(worst, star / low)
    return dict(runs=trials, violations=bad, smallest_ratio_to_lower_bound=float(worst))


def falling(trials=300, top=60):
    """density falls in steps: the chance of a place falls along the list, and the last place decides"""
    rnd = random.Random(2); bad = 0
    for _ in range(trials):
        k = rnd.randint(1, 5); cut = sorted(rnd.sample(range(1, 20), k - 1)) + [20] if k > 1 else [20]; h = sorted((rnd.randint(0, 30) for _ in range(k)), reverse=True)
        if not sum(h): continue
        a = [0] + cut; tot = sum(Fr(x * (a[i + 1] - a[i]), 20) for i, x in enumerate(h)); h = [Fr(x) / tot for x in h]
        # U = mixture of uniform laws on [0, cut_i]: weights from the steps
        mix = [((h[i] - (h[i + 1] if i + 1 < k else 0)) * Fr(cut[i], 20), Fr(cut[i], 20)) for i in range(k)]
        N = rnd.randint(2, 25)
        def q(N, r):                                          # chance of place r: beta integral of a uniform law on [0, m]
            return sum(w * Fr(sum(comb(N, i) * m ** i * (1 - m) ** (N - i) for i in range(r, N + 1))) / (N * m) for w, m in mix if w)
        Q = [q(N, r) for r in range(1, N + 1)]
        bad += sum(Q) != 1; bad += any(y > x for x, y in zip(Q, Q[1:]))
        c = Fr(1, rnd.randint(2, 80))
        bad += all(sum(Q[N - j:]) >= c * j for j in range(1, N + 1)) != (Q[-1] >= c)
        bad += Q[-1] * N < h[-1]                               # N q_N >= f(1)
    return dict(runs=trials, violations=bad)


# 3. Blind needs: every order of the notes, chosen with full knowledge of everything but the blind need, costs at least min(cN, h)
def blind(trials=20000):
    rnd = random.Random(3); bad = 0; tight = 0
    for _ in range(trials):
        N = rnd.randint(1, 12); h = Fr(rnd.randint(0, 12), 12); c = Fr(1, rnd.randint(1, 40))
        seen = sorted(rnd.random() for _ in range(3)); G = [rnd.randint(1, N) for _ in range(4)]          # places of the needs that aren't blind, any engine
        for K in range(N + 1):
            C = c * K + h * (1 - Fr(K, N)) + (1 - h) * Fr(sum(g > K for g in G), 4)
            bad += C < min(c * N, h)
        perfect = min(c * K + h * (1 - Fr(K, N)) + (1 - h) * (K < 1) for K in range(N + 1))
        bad += perfect > min(c * N, h + c)
    return dict(runs=trials, violations=bad)


# 4. Two prices: pinned before the question (p0), searched after it (p1). All choices for three notes and three questions
def two_prices(trials=1500):
    rnd = random.Random(4); bad = 0
    for _ in range(trials):
        n, m = 3, 3; pi = [[Fr(rnd.randint(0, 8), 8) for _ in range(m)] for _ in range(n)]; w = [Fr(1, m)] * m
        M = rnd.randint(1, 12); p1 = Fr(rnd.randint(1, 12)); p0 = p1 * Fr(rnd.randint(0, 10), 10)
        best = min(sum(p0 for i in A) + sum(w[x] * min(sum(p1 if i in S else M * pi[i][x] for i in range(n) if i not in A) for r in range(n + 1) for S in itertools.combinations([i for i in range(n) if i not in A], r)) for x in range(m))
                   for a in range(n + 1) for A in itertools.combinations(range(n), a))
        c1 = p1 / M; pin = [sum(w[x] * min(Fr(1), pi[i][x] / c1) for x in range(m)) > p0 / p1 for i in range(n)]
        rule = sum(p0 if pin[i] else sum(w[x] * (p1 if pi[i][x] > c1 else M * pi[i][x]) for x in range(m)) for i in range(n))
        bad += rule != best
    return dict(runs=trials, violations=bad)


# 5. A wrong moment: notebook up to N', then the list K1 that is best at N* + 1. At most max(N'/N*, (N*+1)/N') times the best bill, for every N up to max(N', N* + 1)
def wrong_moment(trials=3000):
    rnd = random.Random(5); bad = 0; most = 0
    for _ in range(trials):
        L = rnd.randint(4, 16); q = rnd.randint(1, 5); seq = [[rnd.random() < p for _ in range(L)] for p in (rnd.random() for _ in range(q))]; c = Fr(1, rnd.randint(1, 30))
        C = []
        for m in range(L + 1):
            C.append(costs([(1 + sum(s[:m]), 1) for s in seq], m + 1, c))
        ok = [x[-1] <= min(x) for x in C]; star = sum(ok)
        if star == 0 or star >= L + 1: continue
        K1 = min(range(star + 1), key=lambda K: (C[star][K], K))
        for sw in range(1, L + 2):                             # notebook as long as N <= sw
            for N in range(1, min(max(sw, star + 1), L + 1) + 1):
                x = C[N - 1]; bill = x[-1] if N <= sw else x[min(K1, N)]
                q_ = bill / min(x); lim = max(Fr(sw, star), Fr(star + 1, sw), Fr(1)); bad += q_ > lim; most = max(most, float(q_ / lim))
    return dict(runs=trials, violations=bad, closest=most)


# 6. Growth of the best list: elasticity 1 - 1/g, and c K* <= hits
def growth():
    bad = 0; rows = []
    for g in (.4, .7, 1.0, 1.4, 2.0):
        a = 1e-4                                              # flat below a, then u^-g, normalized
        Z = 1 + (math.log(1 / a) if g == 1 else (1 - a ** (g - 1) ) / (g - 1) if g > 1 else (a ** (g - 1) * 1 - 1) / (1 - g) * 1)
        f = lambda u: (max(u, a) / a) ** -g
        inv = lambda y: a * y ** (-1 / g)
        N1, N2 = 1e5, 1.01e5; c = f(.05) / N1; K1, K2 = N1 * inv(c * N1), N2 * inv(c * N2)
        e = math.log(K2 / K1) / math.log(N2 / N1); rows.append((g, e, 1 - 1 / g)); bad += abs(e - (1 - 1 / g)) > 1e-6
        F = a + (a ** g * ((.05 ** (1 - g) - a ** (1 - g)) / (1 - g)) if g != 1 else a * math.log(.05 / a)); bad += c * K1 > F + 1e-12
    return dict(rows=rows, violations=bad)


# 7. Learning: regret of the best list on n past sessions, against the bound 2 B sqrt(ln(2B/d) / 2n) (in misses)
def learning(trials=2000):
    rng = np.random.default_rng(6); over = 0; reg = []
    for _ in range(trials):
        N = int(rng.integers(5, 200)); q = rng.dirichlet(np.full(N, .3)); q = np.sort(q)[::-1] if rng.random() < .5 else q; n = int(rng.integers(20, 400)); c = float(np.exp(rng.uniform(-7, 0)))
        r = rng.choice(N, n, p=q) + 1; K = np.arange(N + 1); H = np.r_[0, np.cumsum(q)]; h = np.searchsorted(np.sort(r), K, side='right') / n
        k = int(np.argmin(c * K - h)); x = float((c * k - H[k]) - np.min(c * K - H)); b = 2 * math.sqrt(math.log(2 / .05) / (2 * n)); over += x > b; reg.append(x / b)
    return dict(runs=trials, over_the_bound=over, allowed=.05 * trials, mean_share_of_the_bound=float(np.mean(reg)), largest=float(np.max(reg)))


# 8. Length of a headline: K headlines of L tokens, each of the K-1 others fits as well with chance 2^-I(L)
def headline():
    rows = []; bad = 0
    for beta in (.5, 1., 2.):
        for ratio in (100., 1000., 10000.):                    # M / p
            best = [min(range(1, 80), key=lambda L: K * L + ratio * (K - 1) * 2 ** (-beta * L)) for K in (20, 200, 2000)]
            f = math.log2(beta * math.log(2) * ratio) / beta; rows.append((beta, ratio, best, f)); bad += max(best) - min(best) > 1 or abs(best[-1] - f) > 1
    return dict(rows=rows, violations=bad)


for name, fn in (('one_switch', one_switch), ('independent', independent), ('falling', falling), ('blind', blind), ('two_prices', two_prices), ('wrong_moment', wrong_moment), ('growth', growth), ('learning', learning), ('headline', headline)):
    if len(sys.argv) > 1 and name not in sys.argv[1:]: continue
    t = time.time(); R[name] = fn(); print(name, {k: v for k, v in R[name].items() if k != 'rows'}, round(time.time() - t, 1), 's', flush=True)
old = json.load(open('data/theory_check.json')) if os.path.exists('data/theory_check.json') else {}
json.dump({**old, **R}, open('data/theory_check.json', 'w'), indent=1)
