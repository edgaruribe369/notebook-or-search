"""Libraries in which people asked explicit questions: at which place does the right document stand? Reads ../growth/ranks/NAME__ENGINE.npz (place: 1 = first, 0 = not found among the first `depth`; n documents).
For every pair: end share; the best list K* for five prices c (price of one headline in misses); a forecast of K* from a random half of the library; what K = 20 wastes; the slope rule.
Usage: libraries.py practice | exam      writes data/libraries_PART.json"""
import glob, json, os, sys
import numpy as np
RANKS = '../growth/ranks/'
PRACTICE = ('scifact', 'cqa_webmasters')
CS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def end_share(place, N, y=.25):
    """smallest value of (share of questions with u > x) / (1 - x), x up to 1 - y, u = (place - 1/2) / N"""
    u = (place - .5) / N; X = np.linspace(0, 1 - y, 76); return float(min((u > x).mean() / (1 - x) for x in X))


def best(r, N, c):
    """K with the smallest c K + share of questions behind K; r = sorted places"""
    K = np.unique(np.r_[0, r[r <= N], N]).astype(int); v = c * K + 1 - np.searchsorted(r, K, side='right') / len(r); i = int(np.argmin(v)); return int(K[i]), float(v[i])


def cost(r, K, c): return float(c * K + 1 - np.searchsorted(r, K, side='right') / len(r))


def cell(name, seed=20261222, halves=20):
    Z = np.load(RANKS + name + '.npz'); N, depth = int(Z['n']), int(Z['depth']); p = Z['place'].astype(np.int64); lost = p == 0; full = not depth or depth >= N
    r = np.sort(np.where(lost, N, p)); rng = np.random.default_rng([seed, sum(map(ord, name))]); out = dict(N=N, questions=len(p), depth=depth, not_found=float(lost.mean()))
    out['hit'] = {k: float((r <= k).mean()) for k in (1, 5, 10, 20, 50, 100)}
    out['end'] = end_share(r, N) if full else None; out['last_quarter'] = float(((r - .5) / N > .75).mean() / .25) if full else None
    out['price'] = {}
    # the half library: every wrong document stays with chance 1/2, the right one stays
    H = [np.sort(1 + rng.binomial(r - 1, .5)) for _ in range(halves)]
    for c in CS:
        K, v = best(r, N, c); f = [best(h, N // 2, 2 * c)[0] * 2 for h in H]; kh = [best(h, N // 2, c)[0] for h in H]
        # forecast: the shape F(u) of the half, the price of the whole: minimize c N u - F(u)  =  best list of the half at the price 2c, twice as long
        out['price'][str(c)] = dict(K=K, cost=v, forecast=float(np.mean(f)), forecast_cost=float(np.mean([cost(r, min(k, N), c) for k in f])), half=float(np.mean(kh)), half_cost=float(np.mean([cost(r, k, c) for k in kh])),
                                    K20=cost(r, 20, c), K5=cost(r, 5, c), K10=cost(r, 10, c), gain=float((r <= 2 ** .5 * K).mean() - (r <= K / 2 ** .5).mean()), everything=float(c * N), nothing=1.)
    return out


if __name__ == '__main__':
    part = sys.argv[1]; names = sorted(os.path.basename(f)[:-4] for f in glob.glob(RANKS + '*.npz')); names = [x for x in names if x.startswith(PRACTICE) == (part == 'practice')]
    R = {x: cell(x) for x in names}; json.dump(R, open(f'data/libraries_{part}.json', 'w'), indent=1); print(len(R), 'pairs')
    for x, d in R.items():
        print(f"{x:26s} N {d['N']:7d} questions {d['questions']:6d} hit@1 {d['hit'][1]:.2f} @20 {d['hit'][20]:.2f} end share {d['end'] if d['end'] is None else round(d['end'], 4)}")
        for c, v in d['price'].items(): print(f"     c {c:6s} K* {v['K']:5d} cost {v['cost']:.3f} | forecast from half {v['forecast']:6.1f} cost {v['forecast_cost'] / v['cost']:.3f} | K* of the half {v['half']:6.1f} cost {v['half_cost'] / v['cost']:.3f} | K=20 {v['K20'] / v['cost']:.2f} K=10 {v['K10'] / v['cost']:.2f} K=5 {v['K5'] / v['cost']:.2f} | slope rule {v['gain'] / np.log(2) / float(c):.0f}")
