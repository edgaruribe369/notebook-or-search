"""Counts the marks of marks_pick.md from raw/pick.jsonl.   writes data/pick.json"""
import json
import numpy as np
from scipy.optimize import minimize
R = [json.loads(l) for l in open('raw/pick.jsonl')]; P = json.load(open('data/pick_engines.json')); C = {}
for r in R: C.setdefault((r['part'], r['K'], r['L']), {})[r['id']] = r
cells = {f'{a} {K} {L}': dict(questions=len(v), first=float(np.mean([x['rank'] == 1 for x in v.values()])), five=float(np.mean([0 < x['rank'] <= 5 for x in v.values()])), tokens=float(np.mean([x['tokens'] for x in v.values()]))) for (a, K, L), v in C.items()}
Ks, Ls = (8, 32, 128, 512), (4, 8, 16, 32); out = dict(cells=cells)
if all(('forum', K, L) in C for K in Ks for L in Ls):
    S = np.array([[cells[f'forum {K} {L}']['first'] for K in Ks] for L in Ls]); k = np.log2(Ks); f = lambda v: 1 / (1 + 2 ** (np.clip(np.exp(v[4]) * (k[None] - v[:4, None]), -50, 50)))
    best = min((minimize(lambda v: ((f(v) - S) ** 2).sum(), np.r_[a, a + 1, a + 2, a + 3, b], method='Nelder-Mead', options=dict(maxiter=20000, maxfev=20000, xatol=1e-7, fatol=1e-12)) for a in (0., 3., 6.) for b in (-1., 0.)), key=lambda r: r.fun)
    out['law'] = dict(success=S.tolist(), fit=f(best.x).tolist(), bits=best.x[:4].tolist(), slope=float(np.exp(best.x[4])), error=float(np.sqrt(((f(best.x) - S) ** 2).mean())))
    print('R1 error of the one law', out['law']['error'], '(at most 0.05)'); print('R2 bits', out['law']['bits'], '(rising)')
g = lambda p, e: float(np.mean(np.array(P[p][e]) <= 1))
if ('files', 512, 0) in C: print('R3 reading 512 files', cells['files 512 0']['first'], 'best engine', max(g('files 0', e) for e in P['files 0']))
if ('files searched', 20, 0) in C: print('R4 all 512', cells['files 512 0']['first'], 'against searched 20', cells['files searched 20 0']['first'])
if ('forum searched', 20, 16) in C: print('R5 searched 20', cells['forum searched 20 16']['first'], 'against all 512', cells['forum 512 16']['first'], '(at most 0.05 lower)')
json.dump(out, open('data/pick.json', 'w'), indent=1)
for k, v in cells.items(): print(f'{k:22s}', v)
