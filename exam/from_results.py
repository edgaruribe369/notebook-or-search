"""The main tables again, from the numbers in ../results, with the public program and nothing else.   python exam/from_results.py [local|cloud]      half a minute"""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import notebook_or_search as T
TEXT = ('words', 'vectors', 'like', 'fusion')                        # these engines need the first message of the session

for group in sys.argv[1:] or ('local', 'cloud'):
    read = lambda name: list(csv.DictReader(open(os.path.join(HERE, '..', 'results', f'{name}_{group}.csv')))); needs, sessions = read('needs'), read('sessions'); n = len(sessions)
    s = sum(int(x['needs']) for x in sessions) / n; p = sum(T.price_factor(int(x['calls'])) for x in sessions) / n; print(f'\n{group}: {n} sessions, {len(needs)} needs, {s:.2f} per session, price factor {p:.2f}')
    print('engine      end share   up to how many notes is the whole list best, for M = 3,000   10,000   30,000   100,000')
    for e in ('words', 'vectors', 'like', 'last', 'times', 'base', 'fusion', 'learned'):
        x = [(int(r[e]), int(r['notes'])) for r in needs if int(r['notes']) >= 20 and (e not in TEXT or r['message_known'] == '1')]; ahead = [(r - 1) / (m - 1) for r, m in x]
        print(f'{e:10s} {T.end_share(x):6.3f}   ', *[f'{T.switch(ahead, T.headline_price(p, s, M)):8,d}' for M in (3e3, 1e4, 3e4, 1e5)])
    price = {(x['set'], x['project'], x['session']): (T.price_factor(int(x['calls'])), int(x['notes'])) for x in sessions}
    for M in (3e3, 1e4, 3e4, 1e5):
        bill = lambda e, K: (sum(20 * f * min(K, N) for f, N in price.values()) + M * sum(int(r[e]) > K for r in needs)) / n
        print(f'M = {M:9,.0f}   tokens per session: everything {bill("base", 10**9):9,.0f}   nothing {bill("base", 0):9,.0f}   last 20 {bill("last", 20):9,.0f}   base 20 {bill("base", 20):9,.0f}   base 100 {bill("base", 100):9,.0f}')
