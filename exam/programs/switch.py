"""Up to which number of notes is the whole list the best list?   switch(u, c): u = share of the other notes that the engine puts ahead of the needed one (one number per need), c = price of a headline in misses.
Exact for notes that are drawn independently: the number of notes behind the needed one is binomial with chance 1 - u. By the theorem there is one switch, so halving finds it."""
import numpy as np
from scipy.stats import binom


def whole_is_best(u, c, N, w=None):
    if c * N > 1: return False
    if N <= 1: return True
    j = np.unique(np.r_[np.arange(1, min(N, 30) + 1), np.round(np.geomspace(1, N, 60)).astype(int)]); v, n = np.unique(np.round(1 - u, 4), return_counts=True) if w is None else (1 - u, w)
    D = (binom.cdf(j[:, None] - 1, N - 1, v[None]) * n).sum(1) / n.sum(); return bool((D >= c * j * (1 - 1e-9)).all())


def switch(u, c):
    lo, hi = 0, int(1 / c) + 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if whole_is_best(u, c, m): lo = m
        else: hi = m
    return lo


if __name__ == '__main__':
    import sys
    sys.path.insert(0, 'code')
    from policy import *
    from exam import both, pooled
    for out in sys.argv[1:]:
        t = Table(out)
        for g, m in both(t):
            s, p = t.need[m].mean(), t.p[m].mean()
            for M in (3e3, 1e4, 3e4, 1e5):
                c = B * p / (s * M); row = [f'{out} {g} M {M:.0f} 1/c {1 / c:.0f}']
                for e in ('words', 'static', 'last', 'base', 'chance'):
                    r, N, _ = pooled(t, e, m & (t.known if e in TEXT else True)); u = (r - 1) / (N - 1); row.append(f'{e} {switch(u, c)} (end share/c {end_share(r, N) / c:.0f})')
                print(' | '.join(row))
