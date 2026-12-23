"""Looked at afterwards: end shares estimated down to the last 5% of the list instead of the last quarter.    data/end_small.json"""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from policy import *
from exam import both, pooled
R = {}
for out in ('exam_local', 'exam_cloud'):
    t = Table(out)
    for g, m in both(t):
        for e in ('words', 'static', 'like', 'last', 'times', 'base', 'fusion', 'chance'): r, N, _ = pooled(t, e, m & (t.known if e in TEXT else True)); R[f'{g} {e}'] = [end_share(r, N), end_share(r, N, y=.05)]
print({k: [round(x, 3) for x in v] for k, v in R.items()}); json.dump(R, open('data/end_small.json', 'w'), indent=1)
