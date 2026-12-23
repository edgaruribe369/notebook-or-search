"""First message of every conversation of the AgentLogs projects in the shared table, in the order of its session numbers. Usage: first_al.py SET ...   (al_a al_b ...)   writes raw/first_SET.pkl"""
import collections, json, pickle, sys
import numpy as np, pyarrow.parquet as pq
S = pq.read_table('../need/raw/agentlogs_sessions.parquet', columns=['repo', 'task', 'created']).to_pydict()
repo, task, when = np.array(S['repo']), np.array(S['task']), np.array([x.timestamp() for x in S['created']])
home = {a: b for a, b in zip(task, repo) if a >= 0 and b >= 0}
repo = np.array([b if b >= 0 else home.get(a, -1) for a, b in zip(task, repo)])
text = pq.read_table('raw/al_prompts.parquet').column('prompt')
for name in sys.argv[1:]:
    R = json.load(open(f'../need/raw/projects_{name}.json')); Z = np.load(f'../need/raw/ev_{name}.npz')['sessions']; out = {}; bad = 0
    for p, r in enumerate(R):
        s = Z[Z[:, 0] == p]; rows = np.flatnonzero(repo == r); by = collections.defaultdict(list)
        for i in rows: by[(round(when[i], 3))].append(i)
        first, taken = [], set()
        for k, t0 in enumerate(s[:, 2]):
            c = [i for i in by[round(t0, 3)] if i not in taken]
            if not c: bad += 1; first.append(''); continue
            taken.add(c[0]); first.append(text[int(c[0])].as_py())
        out[p] = first
    pickle.dump(out, open(f'raw/first_{name}.pkl', 'wb')); print(name, len(R), 'projects', sum(map(len, out.values())), 'first messages', bad, 'without a match', sum(not x for v in out.values() for x in v), 'empty')
