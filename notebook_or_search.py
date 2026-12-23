#!/usr/bin/env python3
"""notebook_or_search: should the memory of an agent be a plain file that it always reads, or a database that it searches?

Both are one thing: sort the notes, show the headlines of the first K, let the agent open what it needs. K = all is the plain file, a small K is the
database. This program says which K is cheapest, and up to how many notes "all" is the right answer. It needs nothing but Python.

    python notebook_or_search.py rule   --needs 7 --calls 140             one number: how long the file should be, from your prices alone
    python notebook_or_search.py places LOG.csv > places.csv              where did the notes stand that were needed again?
    python notebook_or_search.py advise places.csv --calls 40             the answer for your own memory, with error bars
    python notebook_or_search.py show   LOG.csv --calls 40                the list itself: which headlines to show now, best first

LOG.csv      one row per use, oldest session first:    session,note           (a session that used no note: leave the note empty)
places.csv   one row per need:                         session,place,notes    (1 = first of the list; a session without needs: leave the place empty)
"""
import argparse, csv, math, random, sys

FIFTH = .20        # every doubling of a list sorted by past use finds 0.69 * 0.20 = 14% of the needs: measured on 36 practice projects, tested on others
UNSORTED = .75     # end share of a list sorted by similarity to the first message: 0.75 to 0.87 in our tests
# Where needed notes stood in 36 practice projects of agents that write software: 40 equal parts of all needs, place divided by the number of notes.
START = {
    'history': [.0017, .0032, .0046, .0062, .0079, .0102, .0126, .0154, .0185, .022, .0257, .0304, .0353, .0404, .046, .0527, .0599, .0667, .075, .0855, .0964, .1084, .1221, .1375, .1565, .178, .2039, .2349, .2697, .3025, .336, .3746, .4139, .4665, .5369, .6095, .6966, .7721, .8531, .9535],      # sorted by past use
    'message': [.0031, .008, .0142, .0227, .0346, .0456, .0583, .0775, .095, .1183, .1425, .1655, .1927, .2152, .245, .2782, .3077, .3392, .3788, .3972, .4079, .4384, .4705, .5089, .5393, .5751, .6118, .6373, .6639, .6996, .7285, .763, .7928, .8208, .844, .8701, .896, .928, .9625, .9899],      # sorted by similarity (BM25) to the first message of the session
}


def price_factor(calls, write=1.25, read=.1):
    """what one token of the prompt costs in a session of so many model calls, in tokens of fresh input: written to the cache once, then read again by every later call"""
    return write + read * (max(calls, 1) - 1)


def headline_price(factor, needs, miss=10000., headline=20.):
    """c: the price of one more headline, measured in missed notes per need"""
    return headline * factor / (needs * miss)


def one_number(factor, needs, miss=10000., headline=20.):
    """the rule without data: a fifth of the price of knowing nothing goes into the list"""
    return max(1, round(FIFTH / headline_price(factor, needs, miss, headline)))


def endless(q):
    """what a file costs that never stops growing, against the best list, when it is q times longer than the best one (theorem 4)"""
    return q / (1 + math.log(q)) if q > 1 else 1.


def at_most(k, n, v):
    """chance that of n notes, each behind the needed one with chance v, at most k are behind it (binomial, by a continued fraction)"""
    if k >= n or v <= 0: return 1.
    if k < 0 or v >= 1: return 0.
    m = n * v; t = 7.5 * math.sqrt(m)                                 # far away from the mean the answer is 0 or 1 (Chernoff: off by less than 1e-12)
    if k < m - t: return 0.
    if k > m + t + 20: return 1.
    def fraction(a, b, x):                                           # incomplete beta function, method of Lentz
        c, d = 1., 1. - (a + b) * x / (a + 1); d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
        for i in range(1, 10000):
            for e in (i * (b - i) * x / ((a + 2 * i - 1) * (a + 2 * i)), -(a + i) * (a + b + i) * x / ((a + 2 * i) * (a + 2 * i + 1))):
                d = 1. + e * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = 1. + e / c; c = c if abs(c) > 1e-300 else 1e-300; h *= d * c
            if abs(d * c - 1) < 1e-13: break
        return h
    a, b, x = n - k, k + 1, 1 - v; front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(v))
    return front * fraction(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * fraction(b, a, v) / b


def whole_is_best(ahead, c, notes):
    """Is showing all notes the cheapest list?  ahead: for every need, the share of the other notes that stood in front of it.   True if for every j the last j places hold at least c j of the needs"""
    if c * notes > 1: return False
    if notes <= 1: return True
    groups = {}
    for u in ahead: v = round(1 - u, 3 if len(ahead) > 300 else 9); groups[v] = groups.get(v, 0) + 1
    j, js = 1, []
    while j < notes: js.append(j); j = max(j + 1, int(j * 1.15))
    return all(sum(m * at_most(j - 1, notes - 1, v) for v, m in groups.items()) >= c * j * len(ahead) * (1 - 1e-9) for j in js + [notes])


def switch(ahead, c):
    """the switch: up to so many notes the whole list is the best list, and never again above (theorem 1)"""
    low, high = 0, int(1 / c) + 1
    while high - low > 1:
        m = (low + high) // 2
        if whole_is_best(ahead, c, m): low = m
        else: high = m
    return low


def end_share(needs, cut=.75):
    """how full is the end of the list?  1 = as full as by pure chance, 0 = empty.   needs: (place, notes);   smallest value of  share of needs behind x / (1 - x)  for x up to cut"""
    u = sorted((r - .5) / n for r, n in needs); i, low = 0, 1.
    for k in range(76):
        x = cut * k / 75
        while i < len(u) and u[i] <= x: i += 1
        low = min(low, (len(u) - i) / len(u) / (1 - x))
    return low


def curve(needs, start=None, weight=20.):
    """how many needs stand in the first share x of the list: [(x, F(x))].  A start curve counts like so many needs"""
    x = [(r / n, 1.) for r, n in needs] + [(v, weight / len(start)) for v in start or []]; x.sort(); total, F, out = sum(w for _, w in x), 0., []
    for v, w in x: F += w; out.append((v, F / total))
    return out


def best_length(F, c, notes):
    """the number of headlines with the smallest bill  c K + 1 - F(K / notes)"""
    x, f = min(F, key=lambda t: c * notes * t[0] - t[1]); a = c * notes * x - f
    return 0 if min(a, c * notes - 1) >= 0 else notes if c * notes - 1 <= a else min(notes, math.ceil(x * notes - 1e-9))


def share_found(F, x):
    """F(x): the share of the needs among the first share x of the list"""
    f = 0.
    for v, g in F:
        if v > x + 1e-12: break
        f = g
    return f


def order(uses, now, engine='base'):
    """all notes used before session number `now`, best first.  uses: {note: [numbers of the sessions that used it]}
    base = sum of 1 / sqrt(sessions ago), a formula from memory research;  last = last used first;  times = most often used first"""
    score = {}
    for note, js in uses.items():
        js = [j for j in js if j < now]
        if js: score[note] = ((max(js),) if engine == 'last' else (len(js), max(js)) if engine == 'times' else (sum((now - j) ** -.5 for j in js), max(js)))
    return sorted(score, key=lambda n: (tuple(-s for s in score[n]), str(n)))


def read_log(path):
    """sessions in their order, each with the set of notes that it used"""
    sessions, number = [], {}
    for row in csv.DictReader(open(path, newline='', encoding='utf-8')):
        s = row['session']
        if s not in number: number[s] = len(sessions); sessions.append((s, set()))
        if (row.get('note') or '').strip(): sessions[number[s]][1].add(row['note'].strip())
    return sessions


def places(sessions, engine='base'):
    """plays the log again: [(session, place or None, notes)], one row per note that was known at the start of the session and used in it"""
    uses, rows = {}, []
    for k, (name, used) in enumerate(sessions):
        need = [n for n in used if n in uses]
        if need:
            at = {n: i + 1 for i, n in enumerate(order(uses, k, engine))}; rows += [(name, at[n], len(at)) for n in sorted(need, key=at.get)]
        elif uses: rows.append((name, None, len(uses)))
        for n in used: uses.setdefault(n, []).append(k)
    return rows


def read_places(path):
    rows = []
    for i, r in enumerate(csv.DictReader(open(path, newline='', encoding='utf-8'))):
        place = (r.get('place') or '').strip(); rows.append((r.get('session') or str(i), int(place) if place else None, int(r['notes'])))
        if place and not 1 <= int(place) <= int(r['notes']): sys.exit(f'row {i + 2}: place {place} does not fit into a list of {r["notes"]} notes')
    if not any(r[1] for r in rows): sys.exit('no needs in this file')
    return rows


def ranges(rows, c, now, start, draws=200, seed=1):
    """90% ranges of the end share and of the best length: whole sessions are drawn again"""
    by = {}
    for s, r, n in rows: by.setdefault(s, []).append((r, n))
    groups = [[x for x in g if x[0]] for g in by.values()]; dice = random.Random(seed); ends, lengths = [], []
    for _ in range(draws):
        d = [x for g in dice.choices(groups, k=len(groups)) for x in g]
        if d: ends.append(end_share(d)); lengths.append(best_length(curve(d, start), c, now))
    q = lambda v, a: sorted(v)[min(int(a * len(v)), len(v) - 1)]; return (q(ends, .05), q(ends, .95)), (q(lengths, .05), q(lengths, .95))


def bills(F, c, notes, K, needs, miss):
    """tokens per session for a list of K headlines: headlines plus missed notes"""
    return needs * miss * (c * min(K, notes) + 1 - (1. if K >= notes else share_found(F, K / notes)))


def report(F, ahead, c, now, needs, miss, spread=None, own=None):
    N = switch(ahead, c); K = best_length(F, c, now); out = []
    if spread: end = end_share(own); (a, b), (k0, k1) = spread; tail = f' (90% range about {int(N * a / max(end, 1e-9)):,} to {int(N * b / max(end, 1e-9)):,})'; out.append(f'The end of the list is {end:.2f} times as full as by pure chance (90% range {a:.2f} to {b:.2f}).')
    else: tail = ''
    out.append(f'Show everything as long as there are at most about {N:,} notes{tail}.')
    out.append(f'With {now:,} notes: show ' + ('all headlines.' if K == now else 'no list, search only.' if K == 0 else f'the first {K:,} headlines' + (f' (90% range {k0:,} to {k1:,})' if spread else '') + ' and let the agent search for the rest.'))
    out.append('Tokens per session, headlines plus missed notes:   ' + '   '.join(f'{name} {bills(F, c, now, k, needs, miss):,.0f}' for name, k in [('nothing', 0)] + [(f'{k}:', k) for k in sorted({5, 20, 100, K}) if 0 < k < now] + [('everything', now)]))
    return '\n'.join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest='what', required=True)
    def common(q):
        q.add_argument('--calls', type=float, default=50, help='model calls per session (50)'); q.add_argument('--headline', type=float, default=20, help='tokens per headline (20)'); q.add_argument('--miss', type=float, default=10000, help='what it costs in tokens of fresh input if a needed note is not shown (10000)')
        q.add_argument('--write', type=float, default=1.25, help='price of writing a token to the cache (1.25)'); q.add_argument('--read', type=float, default=.1, help='price of reading a token from the cache (0.1)'); q.add_argument('--needs', type=float, help='needed notes per session (from the file; rule: 7)')
        q.add_argument('--notes', type=int, help='how many notes there are now'); q.add_argument('--kind', choices=['history', 'message', 'none'], help='start curve: the list is sorted by past use (history) or by a search with the first message (message)')
    q = sub.add_parser('rule'); common(q)
    q = sub.add_parser('places'); q.add_argument('log'); q.add_argument('--engine', choices=['base', 'last', 'times'], default='base')
    q = sub.add_parser('advise'); q.add_argument('places'); common(q)
    q = sub.add_parser('show'); q.add_argument('log'); common(q)
    a = p.parse_args(argv)
    if a.what == 'places':
        w = csv.writer(sys.stdout, lineterminator='\n'); w.writerow(['session', 'place', 'notes']); w.writerows([(s, r or '', n) for s, r, n in places(read_log(a.log), a.engine)]); return
    factor = price_factor(a.calls, a.write, a.read)
    if a.what == 'rule':
        needs = a.needs or 7; c = headline_price(factor, needs, a.miss, a.headline); K = one_number(factor, needs, a.miss, a.headline)
        print(f'{needs:g} needs per session. A headline costs {a.headline * factor:,.0f} tokens per session, a missed note {a.miss:,.0f}.')
        print(f'Keep the file at {K:,} lines: the notes that were used most often and most recently. Up to {K:,} notes that is all of them.' + ('' if not a.notes else f' You have {a.notes:,}: ' + ('show them all.' if a.notes <= K else f'{a.notes - K:,} go where the agent can search. Showing all of them would cost about {endless(a.notes / K):.1f} times as much.')))
        print(f'If you cannot sort them by past use, keep the whole file up to about {int(UNSORTED / c):,} notes.'); return
    if a.what == 'show':
        log = read_log(a.log); rows = places(log); uses = {}
        for k, (_, used) in enumerate(log):
            for n in used: uses.setdefault(n, []).append(k)
        notes = order(uses, len(log)); a.notes = a.notes or len(notes)
    else: rows = read_places(a.places)
    own = [(r, n) for _, r, n in rows if r]; needs = a.needs or max(len(own), 1) / max(len({s for s, _, _ in rows}), 1); c = headline_price(factor, needs, a.miss, a.headline); now = a.notes or rows[-1][2]; start = START.get(a.kind or 'history')
    if a.what == 'show':
        K = best_length(curve(own, start), c, now); print('\n'.join(notes[:K])); print(f'{K} of {len(notes)} headlines; {len(own)} needs in the log', file=sys.stderr); return
    print(f'{len(own):,} needs in {len({s for s, _, _ in rows}):,} sessions, {needs:.1f} per session. A headline costs {a.headline * factor:,.0f} tokens per session, a missed note {a.miss:,.0f}.')
    print(report(curve(own, start), [(r - 1) / max(n - 1, 1) for r, n in own], c, now, needs, a.miss, ranges(rows, c, now, start), own))
    if len(own) < 100: print(f'Only {len(own)} needs so far: the lengths lean on our start curve, and the switch is a rough guess.')
    big = sorted(own, key=lambda x: x[1]); small, large = big[:len(big) // 2], big[len(big) // 2:]
    if len(own) >= 100 and end_share(large) < .67 * end_share(small): print(f'The end of your list gets emptier while the memory grows ({end_share(small):.2f} in the smaller half of your sessions, {end_share(large):.2f} in the larger one). So the switch comes later than calculated from all of them: nearer to {switch([(r - 1) / max(n - 1, 1) for r, n in small], c):,} notes.')
    K = best_length(curve(own, start), c, now)
    if (a.kind or 'history') == 'history' and 0 < K < now: print(f'In short: keep the {K:,} lines that were used most often and most recently, and as long as there are fewer notes, keep them all.')


if __name__ == '__main__': main()
