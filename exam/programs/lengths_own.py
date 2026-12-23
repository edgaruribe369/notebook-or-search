"""Looked at afterwards: the best length of the list in classes of sessions (sizes of the memory within a factor of 2), every session with its own price and its own needs, M = 10,000, first message (words) and past use (base).     Usage: lengths_own.py OUT ...     writes data/lengths_own.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
outs, sys.argv = sys.argv[1:], sys.argv[:1]
from law_e import *

R = json.load(open('data/lengths_own.json')) if os.path.exists('data/lengths_own.json') else {}
for out in outs:
    t = Table(out)
    for g, m in both(t):
        for e in ('words', 'base'):
            P, L = t.places(e), []
            for k in range(3, 14):
                i = np.flatnonzero(m & (t.N >= 2 ** k) & (t.N < 2 ** (k + 1)) & (t.known if e in TEXT else True))
                if len(i) >= 15 and t.need[i].sum() >= 100:
                    x = cell(t, P, i, 1e4); r = np.concatenate([P[j] for j in i]); n = np.concatenate([np.full(len(P[j]), t.N[j]) for j in i]); L.append(x | dict(found=float(np.mean(r <= x['K'])), whole=bool(x['K'] >= t.N[i].max() or np.mean(r <= x['K']) == 1), end=end_share(r, n)))
            R[f'{out} {g} {e}'] = L; print(out, g, e, [(round(x['notes']), x['K'], round(x['seen'], 2), round(x['end'], 2)) for x in L])
json.dump(R, open('data/lengths_own.json', 'w'), indent=1)
