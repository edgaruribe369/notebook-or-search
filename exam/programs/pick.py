"""A language model reads a list of K headlines, each with a mark of two letters, and a question, and answers with one mark. One step per question: the scores of all K marks are compared.
The list is read once and kept; the questions about it follow one after another (a few at a time while memory allows).
  pick.py mlx   MODEL_FOLDER raw/pick.json OUT.jsonl SECONDS [smoke]      graphics chip
  pick.py torch MODEL_FOLDER raw/pick.json OUT.jsonl SECONDS [smoke]      processor, slow, for tests
Writes one line per question: numbers only. Finished lists are kept when the program is started again."""
import json, os, sys, time

SAY = {'forum': ("Below are notes from earlier work, one per line. Every note has a mark of two letters.\n\n", "\nNew question: {q}\n\nWhich of the notes above is about the same problem? Answer with its two letters only."),
       'files': ("Below are the files of a software project that were used in earlier sessions, one per line. Every file has a mark of two letters.\n\n", "\nAn agent is working on this project right now.\n{q}\n\nWhich of the files above will the agent open next? Answer with its two letters only.")}


class Chip:
    def __init__(s, path):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import KVCache
        s.mx, s.KV = mx, KVCache; s.model, s.tok = load(path); a = s.model.args; s.per = a.num_hidden_layers * a.num_key_value_heads * a.head_dim * 4
    def read(s, ids):
        s.cache = [s.KV() for _ in s.model.layers]; s.n = len(ids)
        for i in range(0, len(ids), 1024): s.model.model(s.mx.array(ids[i:i + 1024])[None], cache=s.cache); s.mx.eval([c.keys for c in s.cache] + [c.values for c in s.cache])
        s.many, s.B = None, max(1, min(16, int(2.5e9 / (len(ids) * s.per))))
    def ask(s, qs, marks):
        """scores of the marks after each question"""
        out = []; m = s.mx.array(marks); s.B = min(s.B, len(qs))            # never more copies of the list than questions (speed only)
        for i in range(0, len(qs), s.B):
            part = qs[i:i + s.B]; L = max(map(len, part)); full = part + [part[-1]] * (s.B - len(part)); x = s.mx.array([q + [q[-1]] * (L - len(q)) for q in full])
            if s.many is None:
                s.many = []
                for c in s.cache: d = s.KV(); d.keys, d.values, d.offset = s.mx.repeat(c.keys[..., :s.n, :], s.B, axis=0), s.mx.repeat(c.values[..., :s.n, :], s.B, axis=0), s.n; s.many.append(d)
            h = s.model.model(x, cache=s.many); h = h[s.mx.arange(len(part)), s.mx.array([len(q) - 1 for q in part])]
            z = (s.model.model.embed_tokens.as_linear(h) if s.model.args.tie_word_embeddings else s.model.lm_head(h))[:, m].astype(s.mx.float32); s.mx.eval(z); out += z.tolist()
            for c in s.many: c.trim(L)
        return out
    def done(s): s.cache = s.many = None; s.mx.clear_cache()


class Processor:
    def __init__(s, path):
        os.environ.setdefault('OMP_NUM_THREADS', '2')
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(2); s.t = torch; s.tok = AutoTokenizer.from_pretrained(path); s.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
    def read(s, ids):
        with s.t.no_grad(): s.cache = s.model(input_ids=s.t.tensor([ids]), use_cache=True).past_key_values
        s.n = len(ids)
    def ask(s, qs, marks):
        out = []
        for q in qs:
            with s.t.no_grad(): o = s.model(input_ids=s.t.tensor([q]), past_key_values=s.cache, use_cache=True)
            s.cache = o.past_key_values; s.cache.crop(s.n); out.append(o.logits[0, -1][marks].tolist())
        return out
    def done(s): s.cache = None


def main():
    kind, path, src, out, budget = sys.argv[1], os.path.expanduser(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]); t0 = time.time(); D = json.load(open(src)); cells = D['smoke' if 'smoke' in sys.argv else 'full']
    e = (Chip if kind == 'mlx' else Processor)(path); enc = lambda x: e.tok.encode(x, add_special_tokens=False); mark = {l: enc(l) for l in D['labels']}; assert all(len(v) == 1 for v in mark.values()); mark = {l: v[0] for l, v in mark.items()}
    probe = 'SPLIT-HERE'
    try: chat = e.tok.apply_chat_template([{'role': 'user', 'content': probe}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError: chat = e.tok.apply_chat_template([{'role': 'user', 'content': probe}], add_generation_prompt=True, tokenize=False)
    front, back = chat.split(probe); have = set()
    if os.path.exists(out): have = {(r['part'], r['K'], r['L'], r['list']) for r in map(json.loads, open(out))}
    print('ready after', round(time.time() - t0, 1), 's', flush=True)
    with open(out, 'a') as f:
        for c in cells:
            t1 = time.time(); n = good = 0
            for i, l in enumerate(c['lists']):
                if (c['part'], c['K'], c['L'], i) in have: continue
                if time.time() - t0 > budget: print('time is over', flush=True); return
                a, b = SAY[c['part'].split()[0]]; H = l['headlines']; g = D['labels'][(7 * i) % 101:][:len(H)] if len(H) < 400 else D['labels'][:len(H)]                # other marks for other lists
                ids = enc(front + a + '\n'.join(m + ': ' + h for m, h in zip(g, H)) + '\n'); e.read(ids); Q = [enc(b.format(q=q['text']) + back) for q in l['questions']]; t2 = time.time(); S = e.ask(Q, [mark[m] for m in g]); t3 = time.time()
                for q, s, x in zip(l['questions'], S, Q):
                    r = q['right']; o = max(range(len(s)), key=s.__getitem__); rank = 1 + sum(v > s[r] for v in s) if r >= 0 else 0; good += rank == 1; n += 1
                    f.write(json.dumps(dict(part=c['part'], K=c['K'], L=c['L'], list=i, size=len(H), id=q['id'], right=r, first=o, rank=rank, tokens=len(ids), asked=len(x), top=round(s[o], 3), of_right=round(s[r], 3) if r >= 0 else None)) + '\n')
                f.flush(); e.done()
            if n: print(c['part'], 'K', c['K'], 'L', c['L'], 'questions', n, 'right', round(good / n, 3), 'tokens of the list', len(ids), round(time.time() - t1, 1), 's, all', round(time.time() - t0, 1), 's', flush=True)
    print('finished', round(time.time() - t0, 1), 's')


main()
