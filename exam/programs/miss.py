"""What does it cost an agent to find a file that nobody named? Counted in tokens of fresh input (w = price of writing a token into the cache, r = price of reading it from there, o = price of an output token).
A search call = a model call whose tools only look around: find, ls, tree, grep, rg, git grep, git ls-files, fd, or the harness's own find/grep/ls tools.
Its bill: the whole context read again (r per token), its own output (o per token), and its result (w once, r at every later call).
M = (bill of all search calls of a session) / (number of files that the session opened) , over sessions with at least one opened file."""
import re, sys
import numpy as np
sys.path.insert(0, 'code')
from needs import project

LOOKS = re.compile(r'^\s*(?:cd\s+[^;&|]+(?:&&|;)\s*)?(?:command\s+)?(?:find|ls|tree|grep|egrep|rg|fd|ag|git\s+grep|git\s+ls-files|which|locate)\b')
TOOLS = {'find', 'grep', 'ls', 'glob'}


def looks(t):
    n = (t['name'] or '').lower()
    return n in TOOLS or (n in ('bash', 'exec_command') and bool(t['command']) and bool(LOOKS.match(t['command'])))


def bills(S, r=.1, w=1.25, o=5., chars=4.):
    """per session: calls, search calls, bill of the search calls, opened files, whole input and output bill, mean context"""
    out = []
    for s in S:
        T = s['T']; b = n = 0; whole = 0; ctx = []
        for i, c in enumerate(s['calls']):
            full = sum(x or 0 for x in (c['input'], c['read'], c['write']))
            whole += r * (c['read'] or 0) + w * ((c['input'] or 0) + (c['write'] or 0)) + o * (c['output'] or 0); ctx.append(full)
            if c['tools'] and all(looks(t) for t in c['tools']):
                size = sum(t.get('chars', 0) for t in c['tools']) / chars
                b += r * full + o * (c['output'] or 0) + size * (w + r * max(T - i - 2, 0)); n += 1
        out.append((T, n, b, len(s['used']), whole, np.mean(ctx)))
    return np.array(out, float)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        S = project(name); B = bills(S); a = B[B[:, 3] > 0]
        print(name, len(S), 'sessions,', len(a), 'with files; search calls', int(a[:, 1].sum()), 'of', int(a[:, 0].sum()), '; bill per search call', round(a[:, 2].sum() / a[:, 1].sum()), '; bill per opened file M =', round(a[:, 2].sum() / a[:, 3].sum()),
              '; per file, median session', round(np.median(a[:, 2] / a[:, 3])), '; share of the whole bill', round(a[:, 2].sum() / a[:, 4].sum(), 3), '; mean context', round(np.average(a[:, 5], weights=a[:, 0])))
