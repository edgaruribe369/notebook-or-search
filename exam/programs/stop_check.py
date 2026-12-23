"""Theorem 4 (the list that stops growing), checked in exact fractions.     writes data/stop_check.json
1. chances A/k for k1 < k <= N, falling chances of at least A/k1 before: min(N, floor(A/c)) is a best list for every price with k1 <= A/c <= k2 and every N <= k2; the bill of the best list lies within c of A (1 + ln q); the whole list costs A q.
2. converse: chances that differ from A/k at one place k > k1 by any amount: some price makes min(N, floor(A/c)) worse than another list."""
import json, math, random
from fractions import Fraction as F

rnd = random.Random(20261222); runs = bad = conv = conv_bad = 0; far = 0.


def chances(A, k1, N):
    """falling chances with h(k) = A/k behind k1 and at least A/k1 before, total 1; None if the rest does not fit"""
    tail = [A / k for k in range(k1 + 1, N + 1)]; rest = 1 - sum(tail); low = A / k1
    if rest < k1 * low: return None
    w = sorted((F(rnd.randint(1, 50)) for _ in range(k1)), reverse=True); s = sum(w); return [low + (rest - k1 * low) * x / s for x in w] + tail


def bills(h, c):
    out, r = [F(1)], F(1)
    for k, x in enumerate(h, 1): r -= x; out.append(c * k + r)
    return out


while runs < 40000:
    A, k1 = F(rnd.randint(5, 40), 100), rnd.randint(1, 6); N = rnd.randint(k1 + 1, 60); h = chances(A, k1, N)
    if h is None: continue
    for _ in range(4):
        x = F(rnd.randint(k1 * 60, 60 * 60), 60); c = A / x; b = bills(h, c); K = min(N, math.floor(x)); runs += 1; bad += b[K] != min(b); q = N / x
        if q >= 1: d = float(b[K]) - float(A) * (1 + math.log(q)); far = max(far, abs(d) / float(c)); bad += abs(d) > float(c) * (1 + 1e-9); bad += b[N] != A * q
    j = rnd.randint(k1 + 1, N); g = h[:]; e = F(rnd.randint(1, 30), 100) * (g[j - 1] - (g[j] if j < N else 0)) if rnd.random() < .5 else -F(rnd.randint(1, 30), 100) * (g[j - 2] - g[j - 1])
    if e == 0: continue
    g[j - 1] -= e; g[0] += e
    if g != sorted(g, reverse=True): continue
    conv += 1; worse = False
    for x in (F(j), F(j) - F(1, 10**6)) + tuple(F(A, 1) / g[j - 1] + F(s, 10**6) for s in (-1, 0, 1)):
        if k1 <= x: c = A / x; b = bills(g, c); worse |= b[min(N, math.floor(x))] != min(b)
    conv_bad += not worse
R = dict(runs=runs, violations=bad, largest_distance_in_headlines=far, converse_runs=conv, converse_violations=conv_bad); print(R); json.dump(R, open('data/stop_check.json', 'w'), indent=1)
