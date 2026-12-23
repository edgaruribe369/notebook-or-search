"""Looked at afterwards: how much of the failure of the word search comes from notes that are only file names?     writes data/short_notes.json
none = the needed file shares no word with the first message (the word search then knows nothing, the order is chance);  some = the others.  End share of the word search for both, memories with at least 20 notes, first message known.
task = on the practice projects each note got a second line, the first message of the session that used the file first (data/prac_file_task.npz, December 22, 21:29).   projects = end share of the word search in every project with at least 100 such needs."""
import json, sys
import numpy as np
sys.path.insert(0, 'code')
from memory import RAW, TOK, first_messages
from needs import words
from shares import load, known, end_share

R = {}
for out in ('prac_file', 'exam_local', 'exam_cloud'):
    n, s, sets = load(out); q = known(n, s) & (n['N'] >= 20); none = np.zeros(len(q), bool)
    for a, name in enumerate(sets):
        Z = np.load(RAW + f'ev_{name}.npz'); E, S = Z['events'], Z['sessions']; names = json.load(open(RAW + f'names_{name}.json')); msgs = first_messages(name, S); E = E[E[:, 4] == 0]
        for p in np.unique(n['project'][n['set'] == a]):
            e = E[E[:, 0] == p]; start = S[S[:, 0] == p][:, 2]; e = e[e[:, 3] >= start[e[:, 1].astype(int)] - 1]; first = {}
            for r in e[np.argsort(e[:, 3], kind='stable')]: first.setdefault(int(r[5]), r[3])
            items = sorted(first, key=lambda i: first[i]); W = [set(TOK.findall(words(names[i][2]).lower())) for i in items]; Q = {}
            for j in np.flatnonzero(q & (n['set'] == a) & (n['project'] == p)):
                k = int(n['session'][j])
                if k not in Q: Q[k] = set(TOK.findall(words(msgs[p][k][0][:4000]).lower()))
                none[j] = not (W[int(n['item'][j])] & Q[k])
    al = np.isin(n['set'], [i for i, x in enumerate(sets) if x.startswith('al')])
    for g, m in (('local', q & ~al), ('cloud', q & al)):
        if not m.any(): continue
        f = lambda k: end_share(n['words'][k], n['N'][k]); x = R[f'{out} {g}'] = dict(needs=int(m.sum()), none=float(none[m].mean()), end=f(m), end_none=f(m & none), end_some=f(m & ~none)); pro = n['set'] * 1000 + n['project']
        e = [(f(m & (pro == p)), int((m & (pro == p)).sum())) for p in np.unique(pro[m]) if (m & (pro == p)).sum() >= 100]; v = np.array([a for a, _ in e]); x['projects'] = dict(n=len(v), quantiles=[float(z) for z in np.quantile(v, (.1, .25, .5, .75, .9))], below_half=float(np.mean(v < .5)), values=sorted(float(z) for z in v) if len(v) < 10 else None)
        if g == 'local':
            ids = np.unique(pro[m]); rng = np.random.default_rng(5); at = {i: np.flatnonzero(m & (pro == i)) for i in ids}; d = []
            for _ in range(1000): i = np.concatenate([at[a] for a in rng.choice(ids, len(ids))]); d.append(f(i))
            x['projects drawn again'] = [float(z) for z in np.quantile(d, (.05, .95))]; x['largest project'] = float(max(len(v) for v in at.values()) / m.sum())
        print(out, g, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in x.items()})
for g in ('local', 'cloud'):
    n, s, sets = load('prac_file_task'); q = known(n, s) & (n['N'] >= 20); al = np.isin(n['set'], [i for i, x in enumerate(sets) if x.startswith('al')]); m = q & (al if g == 'cloud' else ~al); R[f'task {g}'] = end_share(n['words'][m], n['N'][m]); print('one more line', g, round(R[f'task {g}'], 3))
json.dump(R, open('data/short_notes.json', 'w'), indent=1)
