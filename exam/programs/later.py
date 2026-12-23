"""The same needs, asked twice: at the start of the session (question = the first message) and just before the file is opened
(question = the last message of the person, what the agent said and which commands it ran in the last three calls; the call that opens the file is left out).
Notes = file names, all files that earlier sessions of the project used. Second table: only needs whose file name does not stand in the later question.
Usage: later.py NAME ...   (extracts raw/NAME.pkl)     prints and writes data/later_NAME.npz"""
import os, sys, re
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('RAYON_NUM_THREADS', '2')
import numpy as np
sys.path.insert(0, 'code')
from needs import project, words
from memory import Words
from shares import end_share
sys.path.insert(1, '../growth')
import engines as G

COLUMNS = ['session', 'N', 'call', 'words start', 'static start', 'words later', 'static later', 'named', 'said']


def question(s, i):
    q = [p for k, p in s['people'] if k <= i][-1:]
    for c in s['calls'][max(0, i - 3):i]:
        q.append(c['say']); q += [(t['command'] or '') + ' ' + (t['path'] or '') for t in c['tools']]
    return '\n'.join(q + [s['calls'][i]['say']])[-4000:]                # what it says in the call that opens the file, without the call itself


def places(name):
    S = project(name); no, keys, ask, rows = {}, [], [], []
    for j, s in enumerate(S):
        N = len(keys)
        for k, (i, how, top) in s['used'].items():
            if k in no: rows.append((j, N, i, no[k], len(ask), re.sub(r'\.\w+$', '', k.split('/')[-1]).lower())); ask.append(question(s, i))
        for k in s['used']:
            if k not in no: no[k] = len(keys); keys.append(k)
    text = [words(k) for k in keys]; W = Words(text); first = [s['first'][:4000] for s in S]
    dv, qa, qb = (G.static(G.counts(x)) for x in (text, [q or ' ' for q in ask], first)); rng = np.random.default_rng(20261222); out = []
    for j, N, i, x, a, base in rows:
        if N < 20: continue
        t = rng.random(N); at = lambda v: 1 + int(np.sum((v > v[x]) | ((v == v[x]) & (t < t[x]))))
        out.append((j, N, i, at(W.score(words(first[j]), N)), at(dv[:N] @ qb[j]), at(W.score(words(ask[a]), N)), at(dv[:N] @ qa[a]), base in ask[a].lower(), len(ask[a]) > 0))
    return np.array(out).reshape(-1, len(COLUMNS))


def show(name, R):
    for what, m in (('all needs', np.ones(len(R), bool)), ('file not named in the later question', R[:, 7] == 0)):
        print(f'{name}, {what}: {m.sum()} needs')
        for c in (3, 5, 4, 6):
            r, N = R[m, c], R[m, 1]; print(f'   {COLUMNS[c]:13s}', *[f'{np.mean(r <= K):.2f}' for K in (1, 5, 10, 20, 50)], '| last half, quarter, tenth', *[f'{np.mean((r - .5) / N > 1 - y) / y:.2f}' for y in (.5, .25, .1)], '| end share', f'{end_share(r, N):.2f}')


if __name__ == '__main__':
    A = []
    for name in sys.argv[1:]: R = places(name); np.savez_compressed(f'data/later_{name}.npz', rows=R, columns=np.array(COLUMNS)); show(name, R); A.append(R)
    if len(A) > 1: show('together', np.concatenate(A))
