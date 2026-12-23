"""What does every doubling of a list sorted by past use add?  Hit rates at 1, 2, 4, ... headlines, memories with more than 2 x that many notes.   writes data/doublings.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both
R = {}
for out in ('prac_file', 'exam_local', 'exam_cloud'):
    t = Table(out); P = t.places('base')
    for g, m in both(t):
        row = []
        for a in range(0, 11):
            K = 2 ** a; i = np.flatnonzero(m & (t.N >= 4 * K)); 
            if t.need[i].sum() < 300: continue
            r = np.concatenate([P[j] for j in i]); row.append((K, float(np.mean(r <= K)), float(np.mean((r > K) & (r <= 2 * K))), int(len(r)), len(set(t.pro[i]))))
        R[f'{out} {g}'] = row; print(out, g, [(k, round(h, 3), round(d, 3), n, q) for k, h, d, n, q in row])
json.dump(R, open('data/doublings.json', 'w'), indent=1)
