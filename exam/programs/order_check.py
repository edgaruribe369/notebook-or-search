"""Looked at afterwards: the one condition of the switch theorem.  Does a new note leave the order of the others alone?  For the word search (BM25) not always, because rare words weigh more.     writes data/order_check.json
1. the smallest example: message "auth parser", needed note "auth auth", then "parser" and "auth auth auth" arrive.
2. local exam projects: 100 needs each; from a random size of the memory to the next one: how often does the number of notes BEHIND the needed one fall?
3. the same needs in a growing memory (30 sizes from a quarter of the notes to all): after the whole list has stopped being best, does it ever become best again?  Seven prices."""
import json, sys, time
import numpy as np
sys.path.insert(0, 'code')
from memory import RAW, TOK, Words, first_messages
from needs import words
from shares import load, known

R, rng, t0 = {}, np.random.default_rng(11), time.time()


def place(W, q, item, n, tie):
    a = W.score(q, n); return 1 + int(np.sum(a > a[item])) + int(np.sum((a == a[item]) & (tie[:n] < tie[item])))


W = Words(['auth auth', 'parser', 'auth auth auth']); R['example'] = [place(W, 'auth parser', 0, n, np.arange(3)) for n in (1, 2, 3)]; print('example, place of the needed note with 1, 2, 3 notes:', R['example'])
n, s, sets = load('exam_local'); q = known(n, s); steps = falls = 0; again = cases = 0; R['projects'] = {}
for a, name in enumerate(sets):
    Z = np.load(RAW + f'ev_{name}.npz'); E, S = Z['events'], Z['sessions']; names = json.load(open(RAW + f'names_{name}.json')); msgs = first_messages(name, S)[0]; E = E[E[:, 4] == 0]; start = S[:, 2]; e = E[E[:, 3] >= start[E[:, 1].astype(int)] - 1]; first = {}
    for r in e[np.argsort(e[:, 3], kind='stable')]: first.setdefault(int(r[5]), r[3])
    items = sorted(first, key=lambda i: first[i]); W = Words([words(names[i][2]) for i in items]); tie = rng.random(len(items)); m = np.flatnonzero(q & (n['set'] == a) & (n['N'] >= 60))
    if len(m) < 60: continue
    x = [0, 0]
    for j in rng.choice(m, 100):
        text = words(msgs[int(n['session'][j])][0][:4000]); i, N = int(n['item'][j]), int(n['N'][j])
        if N - i < 12: continue
        for k in rng.integers(i + 1, N, 12): b = [z - place(W, text, i, z, tie) for z in (k, k + 1)]; x[0] += 1; x[1] += int(b[1] < b[0])
    steps += x[0]; falls += x[1]; top = int(n['N'][m].max()); low = max(30, top // 4); old = m[n['item'][m] < low]; old = rng.choice(old, min(100, len(old)), replace=False); grid = np.unique(np.round(np.geomspace(low, top, 30)).astype(int)); P = np.array([[place(W, words(msgs[int(n['session'][j])][0][:4000]), int(n['item'][j]), int(z), tie) for z in grid] for j in old]); back = 0
    for c in 1 / np.geomspace(low, 6 * top, 25):
        best = [c * z <= 1 and all(np.mean(P[:, b] > z - y) >= c * y - 1e-12 for y in range(1, z + 1, max(1, z // 200))) for b, z in enumerate(grid)]; cases += 1; f = [i for i, v in enumerate(best) if not v]; back += bool(f) and any(best[f[0]:])
    again += back; R['projects'][name] = dict(notes=top, steps=x[0], falls=x[1], again=int(back)); print(name, R['projects'][name], round(time.time() - t0, 1), 's', flush=True)
R |= dict(steps=int(steps), falls=int(falls), share=float(falls / steps), prices=cases, again=again); json.dump(R, open('data/order_check.json', 'w'), indent=1); print({k: v for k, v in R.items() if k != 'projects'})
