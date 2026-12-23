"""Replays projects session by session. At the start of a session the memory holds every item that was used before (time of use < start of the session).
Question: at which place of the sorted memory do the items stand that this session is going to use again?
Items, uses and numbers of projects: the shared table's raw files ../need/raw/ev_SET.npz and names_SET.json. First messages: my extracts (raw/*.pkl) or raw/al_prompts.parquet.
Usage: memory.py KINDS OUT SET ...      KINDS: file | all     writes data/OUT.npz (one row per need, one row per session)
       memory.py merge OUT PART ..."""
import json, os, pickle, re, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('RAYON_NUM_THREADS', '2')
import numpy as np, scipy.sparse as sp
sys.path.insert(0, 'code')
from needs import words, seconds
sys.path.insert(1, '../growth')
import engines as G

RAW = '../need/raw/'
MINE = {'pi-mono': 'exam_mono', 'tm-pi-mono': 'prac_mono', 'tm-pi-extensions': 'exam_ext', 'pi-web': 'exam_web'}      # names of my extracts of whole session files
TOK = re.compile(r'[a-z0-9]+')
ENGINES = ['words', 'static', 'like', 'last', 'times', 'base', 'fusion', 'chance']
KIND = ['file', 'cmd', 'url', 'name', 'error']


def first_messages(name, sessions):
    """project -> list of (first message, number of model calls) in the order of the session numbers"""
    out = {}
    if name.startswith('al'):
        out = pickle.load(open(f'raw/first_{name}.pkl', 'rb'))
        return {p: [(m, int(c) + 1) for m, c in zip(v, sessions[sessions[:, 0] == p][:, 4])] for p, v in out.items()}
    f = 'raw/' + (MINE.get(name) or 'exam_' + name[3:]) + '.pkl'
    R = sorted((r for r in pickle.load(open(f, 'rb')) if r.get('start') and (name in MINE or (r['calls'] or r['first']) and r['folder'])), key=lambda r: seconds(r['start']))
    S = sessions[sessions[:, 0] == 0]
    assert len(R) == len(S), (name, len(R), len(S))
    assert max(abs(seconds(r['start']) - s[2]) for r, s in zip(R, S)) < 1.5
    return {0: [(r['first'] or '', max(1, len(r['calls']))) for r in R]}


def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class Words:
    """BM25 over a list that only grows: the statistics are those of the items that exist"""
    def __init__(s, texts):
        s.v = {}; rows, cols = [], []
        for i, t in enumerate(texts):
            for w in TOK.findall(t.lower()): rows.append(i); cols.append(s.v.setdefault(w, len(s.v)))
        m = sp.csc_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(texts), len(s.v))); m.sum_duplicates(); m.sort_indices(); s.m = m; s.L = np.asarray(m.sum(1)).ravel(); s.c = np.r_[0, np.cumsum(s.L)]
    def score(s, q, N, k1=1.2, b=.75):
        a = np.zeros(N); avg = max(s.c[N] / N, 1); K = k1 * (1 - b + b * s.L[:N] / avg)
        for w in {s.v[w] for w in TOK.findall(q.lower()) if w in s.v}:
            i = s.m.indices[s.m.indptr[w]:s.m.indptr[w + 1]]; e = np.searchsorted(i, N)
            if e: i = i[:e]; f = s.m.data[s.m.indptr[w]:s.m.indptr[w] + e]; a[i] += np.log(1 + (N - e + .5) / (e + .5)) * f * (k1 + 1) / (f + K[i])
        return a


def features(c, n, known):
    """columns for the learned chance; c = dict of raw columns of one session; without a known first message the text columns are 0"""
    ln, z = np.log, float(known)
    return np.stack([np.ones(n), np.full(n, ln(n + 1)), np.full(n, z), z * c['words'] / (1 + c['words'].max()), z * ln(1 + c['words']), z * c['static'], z * c['like'] / (.1 + c['like'].max()), z * ln(.01 + c['like']), ln(c['ago']), ln(c['times']), c['base'], ln(1 + c['days'])], 1)


COLUMNS = ['one', 'ln notes', 'message known', 'words / best', 'ln words', 'static', 'like / best', 'ln like', 'ln sessions ago', 'ln times', 'base', 'ln days']


def replay(name, kinds, weights=None, sample=None, note=None):
    """yields one dict per project"""
    Z = np.load(RAW + f'ev_{name}.npz'); E, S = Z['events'], Z['sessions']; names = json.load(open(RAW + f'names_{name}.json')); msgs = first_messages(name, S)
    E = E[np.isin(E[:, 4], [0] if kinds == 'file' else range(5))]
    for p in np.unique(S[:, 0]).astype(int):
        e = E[E[:, 0] == p]; s = S[S[:, 0] == p]; start = s[:, 2]; K = len(s); M = msgs[p]; assert len(M) == K
        assert (np.diff(start) >= 0).all()
        e = e[e[:, 3] >= start[e[:, 1].astype(int)] - 1]                 # a branched conversation repeats old calls with their old times: not a use
        # one use = item, session, time of the first use in that session
        key = np.lexsort((e[:, 3], e[:, 5], e[:, 1])); e = e[key]; new = np.r_[True, (e[1:, [1, 5]] != e[:-1, [1, 5]]).any(1)] if len(e) else np.zeros(0, bool); u = e[new]
        first = {}
        for r in u[np.argsort(u[:, 3], kind='stable')]: first.setdefault(int(r[5]), r[3])
        items = sorted(first, key=lambda i: first[i]); no = {i: a for a, i in enumerate(items)}; ft = np.array([first[i] for i in items])
        if not items: continue
        ui = np.array([no[int(i)] for i in u[:, 5]]); us = u[:, 1].astype(int); ut = u[:, 3]
        q = [m[:4000] for m, _ in M]; made = {}
        for i, j, t in zip(ui, us, ut):
            if t == ft[i] and i not in made: made[i] = j
        texts = [words(names[i][2]) + ('\n' + q[made[a]][:300] if note == 'task' else '') for a, i in enumerate(items)]
        W = Words(texts); dv, qv = G.static(G.counts(texts)), G.static(G.counts([x or ' ' for x in q]))
        U = sp.csr_matrix((np.ones(len(ui)), (ui, us)), shape=(len(items), K))
        when = sp.csr_matrix((ut, (ui, us)), shape=(len(items), K))
        o = np.argsort(ut, kind='stable'); ui, us, ut = ui[o], us[o], ut[o]
        rows, info, train, odds = [], [], [], []; rng = np.random.default_rng([20261222, p])
        mine = [np.flatnonzero(False)] * K; by = np.argsort(us, kind='stable'); cut = np.searchsorted(us[by], np.arange(K + 1)); mine = [ui[by[cut[k]:cut[k + 1]]] for k in range(K)]
        for k in range(K):
            N = int(np.searchsorted(ft, start[k])); used = mine[k]; need = used[used < N] if len(used) else used
            info.append((p, k, M[k][1], N, len(used), len(need), len(q[k]), start[k]))
            if not N: continue
            e_ = np.searchsorted(ut, start[k]); i, j, t = ui[:e_], us[:e_], ut[:e_]
            if not len(need) and sample is None and weights is None: continue
            last = np.full(N, -1.); last[i] = t                          # uses are sorted by time, so the last one stays
            ls = np.zeros(N); ls[i] = j; times = np.bincount(i, minlength=N).astype(float)
            said = len(q[k]) > 0; sim = np.maximum(qv[:k] @ qv[k], 0) ** 2 if k and said else np.zeros(k)
            c = dict(words=W.score(words(q[k]), N) if said else np.zeros(N), static=dv[:N] @ qv[k] if said else np.zeros(N), like=np.bincount(i, sim[j], N), last=last, times=times + 1e-9 * (last - start[k]) / 86400, base=np.log(np.bincount(i, (k - j) ** -.5, N)))
            tie = rng.random(N); c['ago'] = k - ls; c['days'] = np.maximum(start[k] - last, 0) / 86400
            place = lambda a, x: 1 + (a[None] > a[x][:, None]).sum(1) + ((a[None] == a[x][:, None]) & (tie[None] < tie[x][:, None])).sum(1)
            if sample is not None:
                X = features({**c, 'times': times}, N, said); neg = rng.choice(N, min(N, sample), replace=False); y = np.isin(np.arange(N), need); pick = np.unique(np.r_[need, neg]); wt = np.where(y[pick], 1., N / len(neg) if len(neg) < N else 1.)
                train.append((X[pick], y[pick], wt, np.full(len(pick), k)))
                if not len(need): continue
            c['fusion'] = sum(1 / (60 + rank(c[a], tie)) for a in ('words', 'static', 'last', 'times'))
            if weights is not None:
                c['chance'] = features({**c, 'times': times}, N, said) @ weights; o_ = np.argsort(-c['chance'], kind='stable'); odds.append((k, c['chance'][o_].astype(np.float32), np.isin(o_, need)))
                if not len(need): continue
            rows.append(np.stack([np.full(len(need), p), np.full(len(need), k), np.full(len(need), N), need] + [place(c[a], need) if a in c else np.zeros(len(need), int) for a in ENGINES], 1))
        yield dict(project=p, rows=np.concatenate(rows) if rows else np.zeros((0, 4 + len(ENGINES)), int), info=np.array(info), train=train, odds=odds, kinds=np.array([names[i][1] for i in items]))


def rank(a, tie):
    o = np.lexsort((tie, -a)); r = np.empty(len(a), int); r[o] = np.arange(1, len(a) + 1); return r


def run(kinds, out, sets, weights=None, note=None):
    t0 = time.time(); R, I, V, Y, A = [], [], [], [], []
    for a, name in enumerate(sets):
        for d in replay(name, kinds, weights, note=note):
            r = np.c_[np.full(len(d['rows']), a), d['rows'], d['kinds'][d['rows'][:, 3]] if len(d['rows']) else np.zeros(0)]; R.append(r); I.append(np.c_[np.full(len(d['info']), a), d['info']])
            for k, v, y in d['odds']: V.append(v); Y.append(y); A.append((a, d['project'], k, len(v)))
        print(name, round(time.time() - t0, 1), 's', flush=True)
    np.savez_compressed(f'data/{out}.npz', odds=np.concatenate(V) if V else np.zeros(0), odds_need=np.concatenate(Y) if Y else np.zeros(0, bool), odds_of=np.array(A), needs=np.concatenate(R).astype(np.int64), sessions=np.concatenate(I), sets=np.array(sets), need_columns=np.array(['set', 'project', 'session', 'N', 'item'] + ENGINES + ['kind']), session_columns=np.array(['set', 'project', 'session', 'T', 'N', 'used', 'needs', 'chars', 'start']))


def merge(out, parts):
    """puts the files of single sets together"""
    Z = [np.load(f'data/{p}.npz') for p in parts]; sets = [str(x) for z in Z for x in z['sets']]; shift = np.cumsum([0] + [len(z['sets']) for z in Z]); keep = {}
    for k in ('needs', 'sessions', 'odds_of'):
        L = []
        for z, s in zip(Z, shift):
            x = z[k].copy()
            if len(x): x[:, 0] += s; L.append(x)
        keep[k] = np.concatenate(L)
    np.savez_compressed(f'data/{out}.npz', odds=np.concatenate([z['odds'] for z in Z]), odds_need=np.concatenate([z['odds_need'] for z in Z]), sets=np.array(sets), need_columns=Z[0]['need_columns'], session_columns=Z[0]['session_columns'], **keep)


if __name__ == '__main__':
    if sys.argv[1] == 'merge': merge(sys.argv[2], sys.argv[3:]); sys.exit()
    kinds, out = sys.argv[1:3]; note = None
    if '+' in kinds: kinds, note = kinds.split('+')
    w = np.array(json.load(open('data/weights.json'))[kinds]['w']) if os.path.exists('data/weights.json') and kinds in json.load(open('data/weights.json')) else None
    run(kinds, out, sys.argv[3:], w, note)
