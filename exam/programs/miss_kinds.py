"""Looked at afterwards: what is the bill of the search calls made of, and how does it grow with the length of a session?      writes data/miss_kinds.json
kinds of a search call: name    = looks for names only (find, ls, tree, fd, git ls-files, rg --files)
                        folder  = searches texts through folders (grep, rg, git grep without named files)
                        named   = searches texts inside files that the command itself names (the agent knew the file already)
                        mixed   = several of these in one call
Prices as in miss.py (w = 1.25, r = 0.1, o = 5)."""
import json, re, shlex, sys
import numpy as np
sys.path.insert(0, 'code')
from miss import LOOKS, TOOLS, looks
from needs import project
from policy import Table
from exam import both

TEXTUAL, NAMES = {'grep', 'egrep', 'fgrep', 'rg', 'ag'}, {'find', 'ls', 'tree', 'fd', 'which', 'locate', 'glob'}
TAKES = {'-e', '-f', '-g', '-t', '-T', '-m', '-A', '-B', '-C', '--glob', '--type', '--include', '--exclude', '--exclude-dir', '--max-count', '--color', '-maxdepth', '--context'}
FILE = re.compile(r'\.[A-Za-z][A-Za-z0-9]{0,7}$|(?:^|/)(?:Makefile|Dockerfile|LICENSE)$')


def clauses(command):
    """the command as lists of words, one per simple command; operators inside quotes stay where they are; what stands behind a pipe is left out"""
    out = []
    for line in command.split('\n'):
        x = shlex.shlex(line, posix=True, punctuation_chars='|&;'); x.whitespace_split = True; x.commenters = ''; w, piped = [], False
        try:
            for k in x:
                if k and set(k) <= set('|&;'):
                    if not piped: out.append(w)
                    w, piped = [], k == '|'
                else: w.append(k)
        except ValueError: pass
        if not piped: out.append(w)
    return [w for w in out if w]


def clause(w):
    if w[0] == 'command': w = w[1:]
    if w[:2] == ['git', 'grep']: w = ['rg'] + w[2:]
    elif w[:2] == ['git', 'ls-files']: return 'name'
    if not w: return None
    if w[0] in NAMES: return 'folder' if w[0] == 'find' and any(x in ('grep', 'rg') for x in w) else 'name'
    if w[0] not in TEXTUAL: return None
    if '--files' in w: return 'name'
    a, rest, pat = 1, [], False
    while a < len(w):
        x = w[a]
        if x in ('2>/dev/null', '2>&1', '>', '2>'): break
        if x.startswith('-') and len(x) > 1:
            if x in ('-e', '--regexp', '-f'): pat = True
            if x in TAKES and '=' not in x: a += 1
        else: rest.append(x)
        a += 1
    t = rest if pat else rest[1:]
    return 'named' if t and all(FILE.search(x) and not re.search(r'[*?{]', x) for x in t) else 'folder'


def kind(t):
    n = (t['name'] or '').lower()
    if n in TOOLS: return 'named' if n == 'grep' and t['path'] and FILE.search(t['path']) else 'folder' if n == 'grep' else 'name'
    k = {clause(w) for w in clauses(t['command'])} - {None}; return k.pop() if len(k) == 1 else 'mixed' if k else 'name'


def bills(S, r=.1, w=1.25, o=5., chars=4.):
    """per session: model calls, opened files, bill of the search calls by kind"""
    out = []
    for s in S:
        T = s['T']; b = dict(name=0., folder=0., named=0., mixed=0.)
        for i, c in enumerate(s['calls']):
            if c['tools'] and all(looks(t) for t in c['tools']):
                full = sum(x or 0 for x in (c['input'], c['read'], c['write'])); size = sum(t.get('chars', 0) for t in c['tools']) / chars; k = {kind(t) for t in c['tools']}
                b[k.pop() if len(k) == 1 else 'mixed'] += r * full + o * (c['output'] or 0) + size * (w + r * max(T - i - 2, 0))
        out.append([T, len(s['used'])] + [b[k] for k in ('folder', 'named', 'name', 'mixed')])
    return np.array(out, float)


def main():
    KIND, R, A = ('folder', 'named', 'name', 'mixed'), {}, []
    for n, f in (('pi-mono', 'exam_mono'), ('tm-pi-mono', 'prac_mono'), ('tm-pi-extensions', 'exam_ext'), ('pi-web', 'exam_web')):
        x = bills(project(f)); x = x[x[:, 1] > 0]; A.append(x); R[n] = dict(M=x[:, 2:].sum() / x[:, 1].sum(), median=float(np.median(x[:, 2:].sum(1) / x[:, 1])), per_file={k: x[:, 2 + a].sum() / x[:, 1].sum() for a, k in enumerate(KIND)}, sessions=len(x))
    x = np.concatenate(A); R['all'] = dict(M=x[:, 2:].sum() / x[:, 1].sum(), share={k: x[:, 2 + a].sum() / x[:, 2:].sum() for a, k in enumerate(KIND)}, per_file={k: x[:, 2 + a].sum() / x[:, 1].sum() for a, k in enumerate(KIND)}, sessions=len(x), files=int(x[:, 1].sum()))
    E = np.array([0, 10, 20, 40, 80, 160, 320, 10**6]); z = np.digitize(x[:, 0], E) - 1; L = [dict(low=int(E[a]), high=int(E[a + 1]), sessions=int((z == a).sum()), files=int(x[z == a, 1].sum()), M=x[z == a, 2:].sum() / x[z == a, 1].sum(), without_named=(x[z == a, 2:].sum() - x[z == a, 3].sum()) / x[z == a, 1].sum()) for a in range(len(E) - 1)]; R['length'] = L
    # the price of a miss at the lengths of the exam's sessions, weighted with their needs
    for out in ('exam_local', 'exam_cloud', 'exam_e'):
        try: t = Table(out)
        except FileNotFoundError: continue
        for g, m in both(t):
            a = np.digitize(np.maximum(t.s['T'], 1), E) - 1
            for n, k in (('all', m), ('above 200 notes', m & (t.N > 200))): R[f'{out} {g} {n}'] = {q: float(np.sum(np.array([l[q] for l in L])[a[k]] * t.need[k]) / t.need[k].sum()) for q in ('M', 'without_named')} | dict(p=float(t.p[k].mean()))
    json.dump(R, open('data/miss_kinds.json', 'w'), indent=1); print(json.dumps(R, indent=1))


if __name__ == '__main__': main()
