"""The same extract as extract_pi.py for sets that were loaded as messages (../need/raw/NAME.msgs.jsonl.gz: tool results cut to 3,000 characters, no token bills).
Usage: extract_msgs.py IN.msgs.jsonl.gz OUT.pkl"""
import gzip, json, pickle, sys, time


def one(s):
    m0 = s['metadata'] or {}
    out = dict(file=s.get('file_path') or s['session_id'], start=m0.get('first_message_timestamp') or s['sent_at'], folder=m0.get('cwd'), first=None, people=[], calls=[])
    where = {}
    for m in s['messages']:
        c = m.get('content') if isinstance(m.get('content'), str) else ''
        if m.get('role') == 'user':
            if out['first'] is None:
                out['first'] = c
            out['people'].append((len(out['calls']), c[:3000]))
        elif m.get('role') == 'assistant':
            tools = []
            for q in m.get('tool_calls') or []:
                g = q.get('function') or {}; a = g.get('arguments')
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        a = {}
                a = a if isinstance(a, dict) else {}
                x = a.get('command')
                r = dict(name=g.get('name'), path=a.get('path') or a.get('file_path'), command=x[:1500] if isinstance(x, str) else None, offset=a.get('offset'), limit=a.get('limit'))
                tools.append(r); where[q.get('id')] = r
            out['calls'].append(dict(t=None, model=m0.get('model'), input=None, output=None, read=None, write=None, cost=None, say=c, tools=tools))
        elif m.get('role') == 'tool':
            r = where.get(m.get('tool_call_id'))
            if r is not None:
                r['chars'] = m.get('chars') or len(c); r['bad'] = bool(m.get('is_error'))
                if r['name'] == 'read' and not r['bad']:
                    r['top'] = c[:400] if not r.get('offset') or r['offset'] in (0, 1) else None
    return out


t0 = time.time()
R = [one(json.loads(l)) for l in gzip.open(sys.argv[1], 'rt')]
pickle.dump(R, open(sys.argv[2], 'wb'))
print(sys.argv[1].split('/')[-1], len(R), 'sessions', round(time.time() - t0, 1), 's', flush=True)
