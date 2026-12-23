"""Cost of three memory files relative to "no list" for prices of a miss from 2,000 to 60,000 tokens, sessions that start with more than 200 notes.   Usage: cut_curve.py OUT ...    writes data/cut_curve.json   (looked at afterwards)"""
import json, os, sys
import numpy as np
sys.argv, outs = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, 'code')
from policy import *
from exam import both
from cut200 import one_number

F = 'data/cut_curve.json'; R = json.load(open(F)) if os.path.exists(F) else {}
for out in outs:
    t = Table(out); t.n['first'] = t.n['item'] + 1
    for g, m in both(t):
        k = m & (t.N > 200); X = R[f'{out} {g}'] = dict(sessions=int(k.sum()), projects=len(set(t.pro[k])), M=[], first=[], base=[], one=[], best=[], lines=[])
        for M in np.geomspace(2000, 60000, 24):
            none = M * t.need[k].mean(); K1 = one_number(t, M); X['M'].append(round(float(M))); X['lines'].append(float(np.minimum(K1, t.N)[k].mean()))
            for a, e, K in (('first', 'first', 200), ('base', 'base', 200), ('one', 'base', K1)): X[a].append(float(t.bill(e, K, M)[k].mean() / none))
            X['best'].append(t.best_fixed('base', M, k)[1] / none)
        print(out, g, X['sessions'], X['projects']); [print(f'   M {M:6d}  first {a:.2f}  base200 {b:.2f}  one {c:.2f} ({l:.0f} lines)  best one length {d:.2f}') for M, a, b, c, d, l in zip(X['M'], X['first'], X['base'], X['one'], X['best'], X['lines'])]
json.dump(R, open(F, 'w'), indent=1)
