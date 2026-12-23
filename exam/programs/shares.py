"""End shares and hits from data/OUT.npz (memory.py). Usage: shares.py OUT ..."""
import sys
import numpy as np


def load(out):
    Z = np.load(f'data/{out}.npz'); nc, sc = list(Z['need_columns']), list(Z['session_columns'])
    return {c: Z['needs'][:, i] for i, c in enumerate(nc)}, {c: Z['sessions'][:, i] for i, c in enumerate(sc)}, list(Z['sets'])


def end_share(place, N, w=None, y=.25):
    """smallest value of (share of needs behind x N) / (1 - x) over all x up to 1 - y"""
    u = (place - .5) / N; w = np.ones(len(u)) if w is None else w; w = w / w.sum()
    X = np.linspace(0, 1 - y, 76); return float(min(w[u > x].sum() / (1 - x) for x in X))


def known(n, s):
    """needs of sessions whose first message is known"""
    k = {(a, b, c) for a, b, c, d in zip(s['set'], s['project'], s['session'], s['chars']) if d > 0}
    return np.array([(a, b, c) in k for a, b, c in zip(n['set'], n['project'], n['session'])], bool)


if __name__ == '__main__':
    for out in sys.argv[1:]:
        n, s, sets = load(out); q = known(n, s); eng = [c for c in n if c in ('words', 'static', 'like', 'last', 'times', 'base', 'fusion', 'chance') and n[c].any()]
        for a, name in enumerate(sets):
            m = q & (n['set'] == a) & (n['N'] >= 20); e = s['set'] == a
            if not m.any(): continue
            print(f"{out} {name}: sessions {e.sum()}, with a known first message {(e & (s['chars'] > 0)).sum()}, needs {m.sum()} in {len(set(zip(n['project'][m], n['session'][m])))} sessions, median N {np.median(n['N'][m]):.0f}")
            for c in eng:
                r, N = n[c][m], n['N'][m]
                print(f'   {c:8s}', *[f'{np.mean(r <= K):.2f}' for K in (1, 5, 10, 20, 50, 100)], '| last half, quarter, tenth', *[f'{np.mean((r - .5) / N > 1 - y) / y:.2f}' for y in (.5, .25, .1)], '| end share', f'{end_share(r, N):.2f}')
