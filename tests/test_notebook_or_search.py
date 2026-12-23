"""python tests/test_notebook_or_search.py      a few seconds, no packages needed"""
import csv, io, math, os, random, sys, tempfile
from contextlib import redirect_stdout
from fractions import Fraction as Q

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import notebook_or_search as T


def tail(V, N, j):
    """exact share of the needs among the last j of N places; V = chance that another note stands behind the needed one, one fraction per need"""
    return sum(sum(math.comb(N - 1, i) * v ** i * (1 - v) ** (N - 1 - i) for i in range(j)) for v in V) / len(V)


def test_binomial():
    dice = random.Random(1)
    for _ in range(300):
        n = dice.randint(1, 60); k = dice.randint(0, n); v = Q(dice.randint(0, 100), 100)
        assert abs(T.at_most(k, n, float(v)) - float(sum(math.comb(n, i) * v ** i * (1 - v) ** (n - i) for i in range(k + 1)))) < 1e-9


def test_one_switch():
    """theorem 1: showing everything is the cheapest list up to the switch and never again; checked against every other length, with exact fractions"""
    dice = random.Random(2)
    for _ in range(60):
        V = [Q(dice.randint(0, 12), 12) if dice.random() < .7 else Q(0) for _ in range(dice.randint(1, 5))]; c = Q(1, dice.randint(3, 16)); best = []
        for N in range(1, int(1 / c) + 3):
            bill = [c * K + tail(V, N, N - K) if K < N else c * N for K in range(N + 1)]; best.append(bill[N] <= min(bill))
        size = sum(best); assert best == [True] * size + [False] * (len(best) - size), 'more than one switch'
        assert T.switch([float(1 - v) for v in V], float(c)) == size


def test_end_share_bounds_the_switch():
    """N* is at least phi / c, and close to it when headlines are cheap: a share h of the needs stands anywhere, all others at the first place"""
    for h in (.1, .3, 1.):
        b = int(1000 * h); u = [(i + .5) / b for i in range(b)] + [0.] * (1000 - b)
        for c in (.02, .003): assert abs(T.switch(u, c) - h / c) <= max(1.5, .03 * h / c), (h, c, T.switch(u, c))


def test_blind_needs():
    """theorem 2: whatever the engine does with the other needs, no list is cheaper than min(c N, h)"""
    dice = random.Random(3)
    for _ in range(300):
        N = dice.randint(1, 60); h = Q(dice.randint(0, 20), 20); c = Q(1, dice.randint(2, 200)); seen = [dice.randint(1, N) for _ in range(6)]
        bill = [c * K + h * (1 - Q(K, N)) + (1 - h) * Q(sum(r > K for r in seen), 6) for K in range(N + 1)]
        assert min(bill) >= min(c * N, h)


def test_best_length():
    """the length found from the curve is the cheapest of all lengths"""
    dice = random.Random(4)
    for _ in range(300):
        N = dice.randint(1, 80); needs = [(min(N, int(dice.random() ** 3 * N) + 1), N) for _ in range(dice.randint(1, 30))]; c = 1 / dice.randint(2, 300)
        bill = [c * K + sum(r > K for r, _ in needs) / len(needs) for K in range(N + 1)]; K = T.best_length(T.curve(needs), c, N); assert bill[K] <= min(bill) + 1e-9


def test_slope_rule():
    """theorem 3 for a power law: K* = (gain per doubling) / (0.69 c), and K* grows like N^(1 - 1/g)"""
    g, low = 1.5, 1e-4; F = lambda x: 0 if x < low else (low ** (1 - g) - x ** (1 - g)) / (low ** (1 - g) - 1); u = [(low ** (1 - g) - (i + .5) / 20000 * (low ** (1 - g) - 1)) ** (1 / (1 - g)) for i in range(20000)]
    curve = T.curve([], u); c = .001; K = {N: T.best_length(curve, c, N) for N in (4000, 32000)}; x = K[4000] / 4000
    assert abs(K[4000] / ((F(x * 2 ** .5) - F(x / 2 ** .5)) / (math.log(2) * c)) - 1) < .05
    assert abs(math.log(K[32000] / K[4000]) / math.log(8) - (1 - 1 / g)) < .05


def test_one_number():
    """if place k is hit with chance A / k, the list of A / c headlines is the cheapest one at every size, and a list wrong by a factor q costs A (q - 1 - ln q) more"""
    A, c = .2, .002; hit = lambda K: sum(A / k for k in range(8, K + 1)); bill = [c * K + 1 - hit(K) for K in range(1001)]
    for N in (20, 60, 99, 101, 200, 1000): assert min(range(8, N + 1), key=lambda K: bill[K]) == min(N, 100) or N > 99 and min(range(8, N + 1), key=lambda K: bill[K]) in (99, 100)
    for q in (.5, 2, 3): assert abs(bill[int(100 * q)] - bill[100] - A * (q - 1 - math.log(q))) < .002
    assert T.one_number(1, 1, 10000, 20) == 100


def test_endless_file():
    """theorem 4: with chances A / k the list of A / c headlines is best (exact fractions), and a file q times longer costs q / (1 + ln q) times as much"""
    dice = random.Random(5)
    for _ in range(200):
        A = Q(dice.randint(5, 25), 100); k1 = dice.randint(1, 5); N = dice.randint(k1 + 1, 60); tail_ = [A / k for k in range(k1 + 1, N + 1)]; rest = 1 - sum(tail_)
        if rest < A: continue
        h = [A / k1 + (rest - A) / k1] * k1 + tail_; x = Q(dice.randint(k1 * 10, 600), 10); c = A / x; bill = [c * K + 1 - sum(h[:K]) for K in range(N + 1)]; K = min(N, int(x))
        assert bill[K] == min(bill)
        if N > x: assert bill[N] == A * (N / x) and abs(float(bill[K]) - float(A) * (1 + math.log(N / x))) <= float(c)
    assert T.endless(1) == T.endless(.5) == 1 and abs(T.endless(10) - 10 / (1 + math.log(10))) < 1e-12


def test_end_share():
    assert T.end_share([(i, 1000) for i in range(1, 1001)]) > .98
    assert T.end_share([(1, 1000)] * 50) == 0
    assert abs(T.end_share([(i, 1000) for i in range(1, 1001)] + [(1, 1000)] * 1000) - .5) < .01


def test_places():
    log = [('a', {'x', 'y'}), ('b', {'x'}), ('c', {'y', 'z'}), ('d', {'x', 'z'}), ('e', set())]
    assert T.order({'x': [0, 1], 'y': [0, 2], 'z': [2]}, 3, 'last') == ['y', 'z', 'x']
    assert T.order({'x': [0, 1], 'y': [0, 2], 'z': [2]}, 3, 'times') == ['y', 'x', 'z']
    assert T.order({'x': [0, 1], 'y': [0, 2], 'z': [2]}, 3, 'base') == ['y', 'x', 'z']                       # 1.58, 1.28, 1.00
    rows = T.places(log); assert [(s, n) for s, _, n in rows] == [('b', 2), ('c', 2), ('d', 3), ('d', 3), ('e', 3)] and rows[-1][1] is None
    assert [r for s, r, _ in rows if s == 'd'] == [2, 3] and [r for s, r, _ in rows if s == 'c'] == [2]


def test_prices():
    assert T.price_factor(1) == 1.25 and abs(T.price_factor(50) - 6.15) < 1e-12
    assert abs(T.headline_price(6.15, 5, 10000, 20) - .00246) < 1e-12


def run(*a):
    s = io.StringIO()
    with redirect_stdout(s): T.main(list(a))
    return s.getvalue()


def test_commands():
    log = os.path.join(os.path.dirname(HERE), 'examples', 'log.csv'); out = run('places', log)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'places.csv'); open(p, 'w').write(out); text = run('advise', p, '--calls', '34'); assert 'Show everything as long as' in text and 'the first' in text
        assert 'all headlines' in run('advise', p, '--calls', '34', '--notes', '30')
    assert len(run('show', log, '--calls', '34').split('\n')) > 20
    assert 'at 46 lines' in run('rule', '--needs', '7', '--calls', '140') and '254 go where' in run('rule', '--calls', '140', '--notes', '300')


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'): f(); print('ok  ', name[5:].replace('_', ' '))
