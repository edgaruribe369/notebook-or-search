"""Material for the reading test: can a language model that has all headlines in front of it pick the right one?   writes raw/pick.json (texts of public data, stay on this machine)
Part A, forum: a note = an older question of the forum cqa_unix (title and text), the question = the title of a newer duplicate. Headline = first L tokens of the note. K = 8, 32, 128, 512 notes, L = 4, 8, 16, 32 tokens.
        Notes that quote the newer title ("Possible Duplicate") are left out. The same 256 questions in all 16 cells. K = 512 is one list; the smaller lists are its parts.
Part B, files: a note = a file that earlier sessions of pi-mono used, headline = its path. The question = the last message of the person and what the agent said and ran in its last three calls before it opened the file.
        Only needs whose file name does not stand in that text. 128 questions, K = 8, 32, 128, 512.
Searched lists: for every question the 20 best of the 512 notes by word search and word vectors together (reciprocal ranks), best first, forum with L = 16 and files; the right one may be missing (right = -1).
data/pick_engines.json keeps where word search, word vectors and both together put the right note among all 512 (numbers only).
Every part also has the smoke version: K = 8 and 32, L = 8, forum cqa_webmasters, 16 questions.
Usage: pick_data.py FOLDER_OF_THE_TOKENIZER"""
import glob, json, random, re, string, sys
import numpy as np
sys.path.insert(0, 'code'); sys.path.insert(1, '../growth')
from tokenizers import Tokenizer
import collect
from needs import project, words
from memory import Words, rank
import engines as G
from later import question

tk = Tokenizer.from_file(sys.argv[1] + '/tokenizer.json'); enc = lambda s: tk.encode(s, add_special_tokens=False).ids
LABELS = [x for x in (a + b for a in string.ascii_uppercase for b in string.ascii_uppercase) if len(enc(x)) == 1 and len(enc('\n' + x + ':')) == 3]
one = lambda s: ' '.join(s.split())


def cut(text, L):
    return tk.decode(enc(one(text))[:L]).strip()


def lists(notes, right, K, seed):
    """parts of K notes; every question goes to the part that holds its right note"""
    n = len(notes); out = []
    for a in range(0, n, K): out.append((range(a, min(a + K, n)), [q for q, g in enumerate(right) if a <= g < a + K]))
    return out


def engines(texts, questions, right):
    """places of the right note for word search, word vectors and both; and the order of both"""
    W = Words(texts); dv, qv = G.static(G.counts(texts)), G.static(G.counts(questions)); n = len(texts); tie = np.random.default_rng(3).random(n); P, O = {k: [] for k in ('words', 'static', 'both')}, []
    for q, v, r in zip(questions, qv, right):
        a, b = rank(W.score(q, n), tie), rank(dv @ v, tie); c = rank(1 / (60 + a) + 1 / (60 + b), tie); O.append(np.argsort(c)); P['words'].append(int(a[r])); P['static'].append(int(b[r])); P['both'].append(int(c[r]))
    return P, O


def searched(part, L, head, texts, questions, right, K=20):
    P, O = engines(texts, questions, right); PLACES[f'{part} {L}'] = P
    return dict(part=part + ' searched', K=K, L=L, lists=[dict(headlines=[head[i] for i in o[:K]], questions=[dict(id=q, text=questions[q], right=(P['both'][q] - 1 if P['both'][q] <= K else -1))]) for q, o in enumerate(O)])


PLACES = {}


def forum(name, n_notes, n_questions, Ks, Ls, seed):
    c = collect.load(name); g = random.Random(seed); pairs, seen = [], set()
    for q, r in zip(c['qtext'], c['right']):
        t = c['text'][int(r[0])]
        if len(r) == 1 and int(r[0]) not in seen and 'possible duplicate' not in t.lower() and one(q).lower() not in one(t).lower() and len(enc(one(t))) >= 32: pairs.append((one(q), int(r[0]))); seen.add(int(r[0]))
    g.shuffle(pairs); pairs = pairs[:n_questions]; have = {r for _, r in pairs}; pool = [i for i in range(len(c['text'])) if i not in have and 'possible duplicate' not in c['text'][i].lower() and len(enc(one(c['text'][i]))) >= 32]
    notes = [r for _, r in pairs] + g.sample(pool, n_notes - len(pairs)); g.shuffle(notes); at = {r: i for i, r in enumerate(notes)}; right = [at[r] for _, r in pairs]; cells = []
    for L in Ls:
        head = [cut(c['text'][i], L) for i in notes]
        for K in Ks: cells.append(dict(part='forum', K=K, L=L, lists=[dict(headlines=[head[i] for i in a], questions=[dict(id=q, text=pairs[q][0], right=right[q] - a[0]) for q in b]) for a, b in lists(notes, right, K, seed) if b]))
        if L == 16 or n_notes < 512: cells.append(searched('forum', L, head, head, [q for q, _ in pairs], right, min(20, n_notes // 2)))
        else: PLACES[f'forum {L}'] = engines(head, [q for q, _ in pairs], right)[0]
    print(name, len(pairs), 'questions', len(notes), 'notes; cells', len(cells)); return cells


def files(name, n_notes, n_questions, Ks, seed):
    S = project(name); g = random.Random(seed); first, order, needs = {}, [], []
    for j, s in enumerate(S):
        for k, (i, how, top) in s['used'].items():
            if k in first:
                q = question(s, i); base = re.sub(r'\.\w+$', '', k.split('/')[-1]).lower(); said = one('\n'.join([c['say'] for c in s['calls'][max(0, i - 3):i]] + [s['calls'][i]['say']]))
                if len(base) > 2 and base not in q.lower() and len(said) > 40: needs.append((j, i, k))
        for k in s['used']:
            if k not in first: first[k] = j; order.append(k)
    late = [x for x in needs if x[0] >= len(S) // 2]; g.shuffle(late); pick, seen = [], set()
    for x in late:                                                              # every file at most once, so that no favorite file carries the result
        if x[2] not in seen: pick.append(x); seen.add(x[2])
        if len(pick) == n_questions: break
    rest = [k for k in order if k not in seen]; notes = [x[2] for x in pick] + g.sample(rest, n_notes - len(pick)); g.shuffle(notes); at = {k: i for i, k in enumerate(notes)}; Q = []
    for j, i, k in pick:
        s = S[j]; person = [p for a, p in s['people'] if a <= i][-1:]; text = 'Last message of the person: ' + one(person[0] if person else '')[:500] + '\nLast steps of the agent:'
        for c in s['calls'][max(0, i - 3):i]: text += '\n- ' + one(c['say'])[:250] + ''.join(' [ran: ' + one((t['command'] or '') + ' ' + (t['path'] or ''))[:200] + ']' for t in c['tools'][:3])
        Q.append((text + '\n- ' + one(s['calls'][i]['say'])[:250], at[k]))
    cells = [dict(part='files', K=K, L=0, lists=[dict(headlines=[notes[i] for i in a], questions=[dict(id=q, text=Q[q][0], right=Q[q][1] - a[0]) for q in b]) for a, b in lists(notes, [r for _, r in Q], K, seed) if b]) for K in Ks]
    cells.append(searched('files', 0, notes, [words(k) for k in notes], [words(q) for q, _ in Q], [r for _, r in Q])); [l['questions'][0].update(text=Q[l['questions'][0]['id']][0]) for l in cells[-1]['lists']]
    print(name, len(Q), 'questions', len(notes), 'notes; mean tokens of a path', round(np.mean([len(enc(x)) for x in notes]), 1)); return cells


if __name__ == '__main__':
    print(len(LABELS), 'marks of two letters'); g = random.Random(1222); g.shuffle(LABELS)
    smoke = forum('cqa_webmasters', 32, 16, (8, 32), (8,), 5); PLACES.clear()
    full = files('exam_mono', 512, 128, (8, 32, 128, 512), 2) + forum('cqa_unix', 512, 256, (8, 32, 128, 512), (4, 8, 16, 32), 1)
    json.dump(PLACES, open('data/pick_engines.json', 'w'))
    json.dump(dict(labels=LABELS[:512], smoke=smoke, full=full), open('raw/pick.json', 'w'))
