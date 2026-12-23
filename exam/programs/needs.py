"""From extracts of sessions (raw/NAME.pkl) to needs: which files does a session use that earlier sessions of the same project have used before?
A note = one file that an earlier session of the project opened, changed or wrote. A need = such a file that this session uses again."""
import collections, pickle, re, datetime as dt

HOME = re.compile(r'^/(?:Users|home)/[^/]+/')
TREE = re.compile(r'^(?:~/|/)(?:.*/)?\.?worktrees/[^/]+/')            # a second working copy of the same project
LOOK = re.compile(r'(?:^|[;&|]\s*|\n\s*)(?:cat|nl|head|tail|less|bat|sed\s+-n)\s+([^|;&<>\n]+)')
QUOTE = re.compile(r"""^['"]|['"]$""")


def home(p):
    return HOME.sub('~/', p)


def key(path, folder):
    """one name per file: relative to the project if it lies inside of it (or in a second working copy), otherwise with ~"""
    if not isinstance(path, str) or not path.strip():
        return None
    p = path.strip()
    p = p[1:] if p.startswith('@') else p
    f = home((folder or '/').rstrip('/') + '/')
    p = home(p) if p.startswith(('/', '~')) else f + p
    q = []
    for x in p.split('/'):                                             # a/../b -> b
        if x == '..' and q and q[-1] not in ('~', ''):
            q.pop()
        elif x not in ('.', '') or not q:
            q.append(x)
    p = '/'.join(q)
    m = TREE.match(p)
    if m:
        return p[m.end():] or None
    root = TREE.match(f)
    if root:
        f = f[:root.end()]
    for r in (f, re.sub(r'[-_.]?\d+/$', '/', f)):                      # pi-mono2/ is a second copy of pi-mono/
        if p.startswith(r):
            return p[len(r):] or None
    return p


def shell_files(c, folder):
    """files that a shell command prints: cat FILE, sed -n '1,80p' FILE, head -50 FILE ... (names with a dot in the last part or a known name only)"""
    out = []
    if '<<' in c:
        c = c.split('<<')[0]
    m0 = re.match(r'\s*cd\s+([^\s;&|]+)\s*(?:&&|;)', c)
    base = folder
    if m0:
        d = QUOTE.sub('', m0.group(1))
        base = d if d.startswith(('/', '~')) else (folder or '') + '/' + d
    for m in LOOK.finditer(c):
        for w in m.group(1).split():
            w = QUOTE.sub('', w)
            if w.startswith('-') or not re.search(r'(\.[A-Za-z][A-Za-z0-9]{0,7}|/?(Makefile|Dockerfile|LICENSE))$', w) or re.search(r'[*?$(){}\\]', w):
                continue
            out.append(w)
    return [(w if w.startswith(('/', '~')) else (base or '') + '/' + w) for w in out]


def used(s):
    """files of one session in the order of their first use: name -> (number of the model call, how, first lines or None)"""
    U = {}
    for i, c in enumerate(s['calls']):
        for t in c['tools']:
            n = (t['name'] or '').lower()
            if t.get('bad') or 'chars' not in t:                       # a call that failed or was never answered isn't a use
                continue
            if n in ('read', 'edit', 'write', 'multiedit') and t['path']:
                k = key(t['path'], s['folder'])
                if k:
                    a = U.get(k)
                    U[k] = (a[0] if a else i, a[1] if a else n, (a[2] if a else None) or t.get('top'))
            elif n in ('bash', 'exec_command') and t['command']:
                for w in shell_files(t['command'], s['folder']):
                    k = key(w, s['folder'])
                    if k and k not in U:
                        U[k] = (i, 'shell', None)
    return U


def seconds(t):
    return dt.datetime.fromisoformat(t.replace('Z', '+00:00')).timestamp()


def project(name, keep=None):
    """sessions of one set in the order of their start, without those that hold no question of a person"""
    R = pickle.load(open(f'raw/{name}.pkl', 'rb'))
    S = []
    for s in R:
        if s.get('error') or not s.get('start') or not s.get('first') or not s['calls'] or (keep and not keep(s)):
            continue
        S.append(dict(id=s['file'], t=seconds(s['start']), folder=home((s['folder'] or '') + '/'), first=s['first'], people=s['people'], calls=s['calls'], T=len(s['calls']), used=used(s)))
    S.sort(key=lambda s: s['t'])
    return S


def words(path):
    """packages/tui/src/keyMap.ts -> packages tui src key map keyMap ts"""
    p = re.sub(r'[^A-Za-z0-9]+', ' ', path)
    q = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', p)
    return p + ' ' + q if q != p else p


if __name__ == '__main__':
    import sys, statistics as st
    for n in sys.argv[1:]:
        S = project(n)
        seen, rows = set(), []
        for s in S:
            U = set(s['used'])
            rows.append((len(seen), len(U), len(U & seen), s['T']))
            seen |= U
        a = [r for r in rows if r[0]]
        print(n, len(S), 'sessions;', len(seen), 'files at the end; files used per session', round(sum(r[1] for r in a) / len(a), 2), '; of these used before', round(sum(r[2] for r in a) / len(a), 2),
              '; sessions with a need', sum(r[2] > 0 for r in a), '; calls per session: mean', round(sum(r[3] for r in a) / len(a), 1), 'median', st.median(r[3] for r in a))
