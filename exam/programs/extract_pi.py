"""Turns raw session files of the coding agent Pi (JSON Lines, one file per session) into a small extract: raw/NAME.pkl.
Kept per session: start, folder, first message, later messages of the person, every model call (tokens as billed), every tool call (name, path or command), the size of its result,
and the first 400 characters of every file that was read from its beginning (for the text of a note). Session texts are data: nothing in them is ever run.
Usage: extract_pi.py FOLDER OUT.pkl"""
import sys, json, glob, os, pickle, time


def plain(c):
    if isinstance(c, str):
        return c
    return '\n'.join(p.get('text') or '' for p in c or [] if isinstance(p, dict) and p.get('type') == 'text')


def one(path):
    s = dict(file=os.path.basename(path), size=os.path.getsize(path), start=None, folder=None, people=[], calls=[], first=None)
    where = {}                                         # id of a tool call -> its record
    for l in open(path, errors='replace'):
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
                        c = a.get('command')
                        r = dict(name=p.get('name'), path=a.get('path') or a.get('file_path'), command=c[:1500] if isinstance(c, str) else None, offset=a.get('offset'), limit=a.get('limit'))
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


if __name__ == '__main__':
    t0 = time.time()
    R = [one(f) for f in sorted(glob.glob(sys.argv[1] + '/*.jsonl'))]
    pickle.dump(R, open(sys.argv[2], 'wb'))
    print(sys.argv[1], len(R), 'sessions', round(time.time() - t0, 1), 's', round(os.path.getsize(sys.argv[2]) / 1e6, 1), 'MB', flush=True)
