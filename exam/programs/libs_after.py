"""Libraries, after marks 9 to 13 were counted: the same numbers without the 11 CQADupStack forums (many posts contain the title of the question), a table per library, exact switch sizes for one question per call,
and the curve for the first figure.   Usage: libs_after.py practice|exam      writes data/libs_after_PART.json, adds the key "library" to data/curves.json (exam only)"""
import collections, json, sys
import numpy as np
sys.path.insert(0, 'code')
import exam, libraries as L
from switch import switch

part = sys.argv[1]; R = json.load(open(f'data/libraries_{part}.json')); fam = lambda k: 'forums' if k.startswith('cqa_') else k.split('__')[0]; OUT = dict(pairs=len(R))


def count(R):
    """the sealed counting of exam.libraries, on a part of the pairs"""
    rows = [(k, c, x) for k, v in R.items() for c, x in v['price'].items() if v['end'] is not None or x['K'] <= v['depth'] / 2]; e = np.array([v['end'] for v in R.values() if v['end'] is not None])
    fc = np.array([x['forecast_cost'] / x['cost'] for _, _, x in rows]); k20 = np.array([x['K20'] / x['cost'] for _, _, x in rows]); un = np.array([x['half_cost'] / x['cost'] for _, _, x in rows]); big = [(c, x) for _, c, x in rows if x['K'] >= 5]
    gr = np.array([x['K'] / max(x['half'], .5) for _, x in big]); sl = np.array([x['gain'] / np.log(2) / float(c) / x['K'] for c, x in big])
    return dict(pairs=len(R), full=len(e), cells=len(rows), end_ok=float(np.mean(e <= .1)) if len(e) else None, end_median=float(np.median(e)) if len(e) else None, end_max=float(e.max()) if len(e) else None, forecast_ok=float(np.mean(fc <= 1.05)), forecast_mean=float(fc.mean()), forecast_max=float(fc.max()),
                grow_median=float(np.median(gr)) if len(gr) else None, grow_ok=float(np.mean(gr < 2)) if len(gr) else None, slope_ok=float(np.mean((sl < 1.5) & (sl > 1 / 1.5))) if len(sl) else None, k20_mean=float(k20.mean()), k20_max=float(k20.max()), unchanged_mean=float(un.mean()), unchanged_max=float(un.max()))


OUT['all'] = count(R); rest = {k: v for k, v in R.items() if fam(k) != 'forums'}; OUT['without forums'] = count(rest) if rest else None; forums = {k: v for k, v in R.items() if fam(k) == 'forums'}; OUT['forums'] = count(forums) if forums else None
tab = collections.defaultdict(list)
for k, v in R.items():
    Z = np.load(L.RANKS + k + '.npz'); p = Z['place'].astype(np.int64); d = dict(engine=k.split('__')[1], N=v['N'], questions=v['questions'], hit1=v['hit']['1'], hit20=v['hit']['20'], end=v['end'], K={c: x['K'] for c, x in v['price'].items()}, cost={c: x['cost'] for c, x in v['price'].items()})
    if v['end'] is not None: d['switch'] = switch((p - 1) / (v['N'] - 1), 20 * 1.25 / 1e4)
    tab[fam(k)].append(d)
OUT['table'] = tab
Y = np.r_[0, .01, .02, .03, .05, .075, np.arange(.1, 1.001, .05)]; C = []
for k, v in R.items():
    if v['end'] is None: continue
    p = np.load(L.RANKS + k + '.npz')['place'].astype(np.int64); u = (p - .5) / v['N']; C.append([float(np.mean(u > 1 - y)) for y in Y])
OUT['curve'] = [(float(y), float(m)) for y, m in zip(Y, np.median(C, 0))]
for k in ('all', 'without forums', 'forums'): print(k, json.dumps(OUT[k]))
for f, T in tab.items():
    q = lambda g: [round(float(x), 3) for x in np.quantile(g, (0, .5, 1))]; e = [t['end'] for t in T if t['end'] is not None]; print(f, len(T), 'pairs, N', sorted({t['N'] for t in T}), 'hit@1', q([t['hit1'] for t in T]), 'end', q(e) if e else None, 'switch at one question per call', q([t['switch'] for t in T if 'switch' in t]) if e else None, {c: q([t['K'][c] for t in T]) for c in ('0.001', '0.003', '0.01')})
json.dump(OUT, open(f'data/libs_after_{part}.json', 'w'), indent=1)
if part == 'exam': c = json.load(open('data/curves.json')); c['library'] = OUT['curve']; json.dump(c, open('data/curves.json', 'w'))
