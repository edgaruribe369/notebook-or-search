"""N* for all eight engines and for more prices of a miss (the exact condition of theorem 1a with binomial numbers, places of all needs in memories with at least 20 notes).    Usage: switch_all.py OUT ...     writes data/switch_all.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both, pooled
from switch import switch

R = json.load(open('data/switch_all.json')) if os.path.exists('data/switch_all.json') else {}; K = json.load(open('data/miss_kinds.json'))
for out in sys.argv[1:]:
    t = Table(out)
    for g, m in both(t):
        s, p = t.need[m].mean(), t.p[m].mean(); X = R[f'{out} {g}'] = dict(needs_per_session=float(s), p=float(p)); k = K[f'{out} {g} all']
        for name, M in (('1000', 1e3), ('3000', 3e3), ('10000', 1e4), ('30000', 3e4), ('100000', 1e5), ('names', K['all']['per_file']['name']), ('same length', k['M']), ('same length, without named files', k['without_named'])):
            c = B * p / (s * M); x = X[name] = dict(M=float(M), longest=1 / c, fifth=.2 / c)
            for e in ('words', 'static', 'like', 'last', 'times', 'base', 'fusion', 'chance') if name in ('3000', '10000', '30000', '100000') else ('words', 'base'):
                r, N, _ = pooled(t, e, m & (t.known if e in TEXT else True)); u = np.round((r - 1) / (N - 1), 3); x[e] = int(switch(u, c))
            print(out, g, name, {a: round(b) for a, b in x.items()}, flush=True)
json.dump(R, open('data/switch_all.json', 'w'), indent=1)
