"""Looked at afterwards: how much of figure "predicted length against best length" is only the price on both axes?    data/dots.json -> data/dots_check.json"""
import json
import numpy as np
D = [d for d in json.load(open('data/dots.json')) if not d['whole'] and d['law'] < d['notes']]; R = {}
for M in (3000, 10000, 30000):
    d = [x for x in D if x['M'] == M]; a, b = np.log([x['law'] for x in d]), np.log(np.maximum([x['best'] for x in d], 1)); r = float(np.corrcoef(a, b)[0, 1]); R[str(M)] = dict(projects=len(d), correlation=r, explained=float(1 - np.var(b - a) / np.var(b)), median=float(np.exp(np.median(b - a))), within15=float(np.mean(np.abs(b - a) < np.log(1.5))))
print(json.dumps(R, indent=1)); json.dump(R, open('data/dots_check.json', 'w'), indent=1)
