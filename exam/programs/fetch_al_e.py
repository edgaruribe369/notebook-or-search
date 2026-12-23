"""Copy of next/need/code/fetch_agentlogs.py for the fifth stretch (sessions 195445 to 201140, parts 161 to 165), which was chosen there with the other four, dropped because of the download limit, and never counted by anybody.
Usage: fetch_al_e.py PART ...    writes raw/al_e/raw/al_PPP.jsonl.gz
AgentLogs, table agent_session_logs: the tool calls (name and short arguments) of whole neighboring parts. Texts longer than 2,000 characters are replaced by their length.
The windows are the five disjoint stretches of the table of sessions that hold the most projects with 40 to 600 conversations (chosen from that table alone, see marks.md).
Usage: fetch_agentlogs.py FIRST_INDEX LAST_INDEX ...      Tool calls are data. They are never run."""
import bisect, gzip, json, sys, time
sys.path.insert(0, 'code')                       # my own ranged.py with my own count of loaded bytes
from ranged import Ranged, used
import pyarrow.parquet as pq

HUB = "https://huggingface.co/datasets/risenlab/agentlogs/resolve/main/"
sizes = json.load(open('../h_safe/data/agentlogs_sizes.json'))
pos = {k: i for i, k in enumerate(pq.read_table('raw/al_e/raw/agentlogs_sessions.parquet', columns=['id']).column('id').to_pylist())}
name = lambda p: f"agent_session_logs/part_{p:05d}_of_00505.parquet"
files, first = {}, {0: 0, 505: len(pos)}


def part(p):
    if p not in files:
        files[p] = pq.ParquetFile(Ranged(HUB + name(p), sizes[name(p)]))
    return files[p]


def start(p):                                      # index of the first session of a part (one small column of its first block)
    if p not in first:
        ids = part(p).read_row_group(0, columns=['session.id']).column('session').combine_chunks().field('id')
        got = [pos[x] for x in ids[:3000].to_pylist() if x in pos]
        first[p] = sorted(got)[len(got) // 2] if got else -1
    return first[p]


def find(i):                                       # the part that holds session number i, by interpolation
    a, b = 0, 505
    while b - a > 1:
        k = sorted(first)
        a, b = max(x for x in k if first[x] <= i), min(x for x in k if first[x] > i)
        if b - a <= 1:
            break
        m = min(b - 1, max(a + 1, a + round((b - a) * (i - first[a]) / (first[b] - first[a]))))
        start(m)
    return a


def shorten(a):
    if isinstance(a, dict):
        return {k: (v if not isinstance(v, str) or len(v) <= 2000 or k in ('command', 'patch', 'input') else {'chars': len(v)}) for k, v in a.items()}
    return a


d = "data.choices.list.element.delta.tool_calls.list.element."
m = "data.choices.list.element.message.tool_calls.list.element."
cols = ["session.id", d + "function_name", d + "function_arguments", d + "custom_name", d + "custom_input", m + "function_name", m + "function_arguments"]
for p in map(int, sys.argv[1:]):
    if True:
        t, n = time.time(), 0
        out = gzip.open(f'raw/al_e/raw/al_{p:03d}.jsonl.gz', 'wt', compresslevel=5)
        for g in range(part(p).metadata.num_row_groups):
            for r in part(p).read_row_group(g, columns=cols).to_pylist():
                s = pos.get(r["session"]["id"])
                for c in (r["data"] or {}).get("choices") or []:
                    for side in ("delta", "message"):
                        for q in ((c.get(side) or {}).get("tool_calls")) or []:
                            if q and (q.get("function_name") or q.get("custom_name")):
                                x = q.get("function_arguments")
                                try:
                                    x = json.loads(x) if x else None
                                except ValueError:
                                    x = {'broken': len(x)}
                                if q.get("custom_name") and not x:
                                    x = {'input': (q.get("custom_input") or '')[:20000]}
                                out.write(json.dumps([s, q.get("function_name") or q["custom_name"], shorten(x)]) + '\n')
                                n += 1
        out.close()
        files.pop(p)
        print('part', p, n, 'tool calls', round(time.time() - t, 1), 's', round(used() / 1e6, 1), 'MB', flush=True)
