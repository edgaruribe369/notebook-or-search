"""AgentLogs: the first message ("prompt") of every session, in the row order of ../need/raw/agentlogs_sessions.parquet. Writes raw/al_prompts.parquet (stays on this machine).
Run with a Python that has pyarrow."""
import json, sys, time
sys.path.insert(0, 'code')
from ranged import Ranged, used, get
import pyarrow as pa, pyarrow.parquet as pq
ds = 'risenlab/agentlogs'
t0 = time.time()
f = json.loads(get(f"https://huggingface.co/api/datasets/{ds}/tree/main/agent_sessions"))
out = []
for x in f:
    pf = pq.ParquetFile(Ranged(f"https://huggingface.co/datasets/{ds}/resolve/main/{x['path']}", x['size']), pre_buffer=False)
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=['id', 'prompt'])
        out.append(pa.table({'id': t.column('id').cast(pa.string()), 'prompt': pa.array([(p or '')[:6000] for p in t.column('prompt').to_pylist()], pa.string())}))
    print(x['path'], round(time.time() - t0), 's', round(used() / 1e6, 1), 'MB', flush=True)
t = pa.concat_tables(out)
S = pq.read_table('../need/raw/agentlogs_sessions.parquet', columns=['id'])
a, b = t.column('id').combine_chunks(), S.column('id').cast(pa.string()).combine_chunks()
assert len(a) == len(b) and a.equals(b), 'rows are not in the same order'
pq.write_table(t.select(['prompt']), 'raw/al_prompts.parquet', compression='zstd')
print(len(t), 'prompts', round(time.time() - t0), 's')
