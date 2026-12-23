"""Public sessions of the coding agent Pi: loads every session once and keeps an extract, no raw file.
Kept per session: start, folder, first message, later messages of the person, every model call (tokens as billed), every tool call (name, path or command), the size of its result,
and the first 400 characters of every file that was read (for the text of a note).
Usage: fetch_pi.py DATASET OUT.pkl"""
import sys, json, re, pickle, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'code')
from ranged import get, used


def tree(ds):
    url, f = f"https://huggingface.co/api/datasets/{ds}/tree/main?recursive=true", []
    while url:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60)
        f += json.load(r)
        m = re.search(r'<([^>]+)>; rel="next"', r.headers.get('Link') or '')
        url = m.group(1) if m else None
    return sorted((x['path'], x['size']) for x in f if x['path'].endswith('.jsonl') and 'manifest' not in x['path'])


def plain(c):
    if isinstance(c, str):
        return c
    return '\n'.join(p.get('text') or '' for p in c or [] if p.get('type') == 'text')


def one(x):
    path, size = x
    try:
        text = get(f"https://huggingface.co/datasets/{ds}/resolve/main/{path}").decode('utf8', 'replace')
    except Exception as e:
        return dict(file=path, error=str(e)[:80])
    s = dict(file=path, size=size, start=None, folder=None, people=[], calls=[], first=None)
    where = {}                                         # id of a tool call -> its record
    for l in text.split('\n'):
        if not l.strip():
            continue
        try:
            e = json.loads(l)
        except Exception:
            continue
        t = e.get('type')
        if t == 'session' and s['start'] is None:
            s.update(start=e.get('timestamp'), folder=e.get('cwd'), id=e.get('id'), parent=e.get('parentSession'))
        elif t == 'message':
            m = e['message']
            role = m.get('role')
            if role == 'user':
                p = plain(m.get('content'))
                if s['first'] is None:
                    s['first'] = p[:20000]
                s['people'].append((len(s['calls']), p[:3000]))
            elif role == 'assistant':
                u = m.get('usage') or {}
                tools = []
                for p in m.get('content') or []:
                    if isinstance(p, dict) and p.get('type') == 'toolCall':
                        a = p.get('arguments') or {}
                        a = a if isinstance(a, dict) else {}
                        r = dict(name=p.get('name'), path=a.get('path') or a.get('file_path'), command=(a.get('command') or '')[:1500] or None, offset=a.get('offset'), limit=a.get('limit'))
                        tools.append(r)
                        where[p.get('id')] = r
                s['calls'].append(dict(t=e.get('timestamp'), model=m.get('model'), input=u.get('input'), output=u.get('output'), read=u.get('cacheRead'), write=u.get('cacheWrite'),
                                       cost=(u.get('cost') or {}).get('total'), say=plain(m.get('content'))[-600:], tools=tools))
            elif role == 'toolResult':
                r = where.get(m.get('toolCallId'))
                if r is not None:
                    p = plain(m.get('content'))
                    r['chars'] = len(p)
                    r['bad'] = bool(m.get('isError'))
                    if r['name'] == 'read' and not r['bad']:
                        r['top'] = p[:400] if not r.get('offset') or r['offset'] in (0, 1) else None
    return s


ds, out = sys.argv[1], sys.argv[2]
t0 = time.time()
files = tree(ds)
with ThreadPoolExecutor(6) as ex:
    R = list(ex.map(one, files))
pickle.dump(R, open(out, 'wb'))
print(ds, len(R), 'sessions', sum('error' in r for r in R), 'errors', round(used() / 1e6), 'MB used in total', round(time.time() - t0), 's', flush=True)
