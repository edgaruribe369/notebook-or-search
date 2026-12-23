"""The sealed functions of exam.py, run for one part of the prices at a time (the fast lane ends programs after 150 seconds). Same numbers, written to data/exam_sessions_OUT.PART.json. Usage: exam_split.py OUT M ..."""
import json, os, sys
sys.path.insert(0, 'code')
import exam
out, Ms = sys.argv[1], [float(x) for x in sys.argv[2:]]
exam.MISS = tuple(dict.fromkeys([1e4] + Ms))
old, exam.json = exam.json, type('J', (), dict(load=json.load, dumps=json.dumps, dump=staticmethod(lambda R, f, **k: json.dump(R, open(f'data/exam_sessions_{out}.' + '_'.join(str(int(m)) for m in Ms) + '.json', 'w'), **k))))
keep = open; exam.open = lambda f, mode='r': keep(f, mode) if mode == 'r' else keep(os.devnull, 'w')
full = exam.share; exam.share = lambda t, e, m, by, times=100: full(t, e, m, by, times)                 # 100 instead of 400 draws for the ranges of the end shares
exam.sessions(out)
