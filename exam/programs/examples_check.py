"""The two worked examples behind the growth theorem, checked place by place (no formula for long lists).   writes data/examples_check.json
1. forgetting: a note at place k is needed with a chance like k^-d (sorted by age, no other notes ahead).   2. every doubling finds the same share: chance A / k."""
import json
import numpy as np
R = dict(forgetting=[], one_number=[])
def best(P, c, N):                                                       # P: chances of the places 1..N, sum 1
    C = c * np.arange(N + 1) + 1 - np.r_[0, np.cumsum(P)]; return int(np.argmin(C)), C
for d in (.3, .5, .7, .9):
    for want in (50, 100, 400, 2000):
        c = (1 - d) / want; ok = []
        for N in range(1, int(4 * want)):
            P = np.arange(1, N + 1) ** -d; ok.append(P[-1] / P.sum() >= c)
        star = ok.index(False); assert not any(ok[star:]); row = dict(d=d, formula=want, exact=star, ratio=star / want, later=[])
        for m in (2, 4, 10):
            N = m * want; P = np.arange(1, N + 1) ** -d; P /= P.sum(); K, C = best(P, c, N); f = N * m ** (-1 / d); row['later'].append((m, K, f, float(C[min(int(np.ceil(f)), N)] / C[K])))
        R['forgetting'].append(row); print(d, want, 'exact', star, round(star / want, 2), [(m, K, round(f, 1), round(b, 3)) for m, K, f, b in row['later']])
bad = 0
for A in (.1, .2, .3):
    for c in (.01, .003, .001, .0003):
        for N in (20, 50, 100, 300, 1000, 5000):
            k = np.arange(1, N + 1); P = A / k; first = 1 - P[1:].sum(); P[0] = first                    # the rest of the needs stands at place 1
            if first < P[1]: continue
            K, C = best(P, c, N); want = min(N, A / c); bad += abs(K - want) > 1.0001
            for q in (.5, 2):
                L = int(round(q * A / c))
                if 5 <= L <= N and 5 <= A / c <= N: e = C[L] - C[K]; R['one_number'].append((A, c, N, q, float(e), float(A * (L / (A / c) - 1 - np.log(L / (A / c))))))
e = np.array(R['one_number']); print('one number: length wrong in', bad, 'cases; largest error of the price of a wrong length', float(np.abs(e[:, 4] - e[:, 5]).max()), 'of', float(e[:, 5].max())); R['one_number_bad'] = int(bad)
json.dump(R, open('data/examples_check.json', 'w'), indent=1)
