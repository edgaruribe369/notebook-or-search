# The law and its proofs

Everything on this page is checked by `tests/test_notebook_or_search.py` on small examples. The paper has the same proofs with formulas set properly.

## The setting

A memory holds N notes. Every note has a headline (one line). At the start of a session an *engine* sorts the notes with whatever is known at that time: the first message, the history, the date. The headlines of the first K notes enter the prompt. K = N is the plain file ("notebook"), a small K is the database.

- One headline costs `b p` tokens of fresh input per session: b tokens, each written to the cache once (price w) and read again in the T - 1 later calls (price r), so `p = w + r (T - 1)`.
- A note that the session needs and that isn't shown costs `M` tokens: the agent finds it out again, or makes a mistake.
- A session needs s notes on average. Take one of all needs at random; its note stands at place R of the list. H(K) = P(R <= K) is the hit rate.

The bill of a session, divided by s M, is

    C(K) = c K + 1 - H(K),        c = b p / (s M).

c is the price of one headline, measured in misses. A list is *best* if no other length has a smaller bill.

**Known since 1951** (the newsvendor; Arrow, Harris and Marschak): go on as long as the chance that the needed note stands exactly at the next place is above c.

## Theorem 1: there is one switch

Let D(j) be the share of the needs whose note stands among the *last* j places of the list.

**(a)** The whole list is a best list exactly if D(j) >= c j for every j = 1, ..., N.

*Proof.* C(N - j) - C(N) = H(N) - H(N - j) - c j = D(j) - c j. ∎

Now let the memory grow by notes that the present needs do not concern, and let a new note leave the order of the others, the needs and the prices as they are.

**(b)** There is one number N\* <= 1/c: the whole list is best for N <= N\* and never again above it.

*Proof.* A new note can only raise the number of notes behind the needed one, or leave it. So D(j) never rises when notes are added. If the condition of (a) holds for N + 1 notes, it holds for N. The sizes at which the notebook is best therefore form an unbroken row that starts at the bottom. With j = N the condition says 1 >= c N. ∎

**(c)** Let the other notes be independent draws. For a need let V be the chance that such a note stands behind the needed one (V differs from need to need). Define the *end share*

    phi = the smallest value of P(V <= y) / y over all y between 0 and 1.

Then N\* >= phi / c (rounded down), and c N\* goes to phi when c goes to 0.

*Proof.* Given V, the number of notes behind the needed one is binomial with N - 1 draws and chance V. Let V' be uniform between 0 and 1 with chance phi, and 1 otherwise. By the definition of phi, V is stochastically smaller than V', and so are the binomial numbers. A binomial number whose chance is uniform takes each of the values 0, ..., N - 1 equally often. So D(j) >= phi j / N, and this is at least c j as long as N <= phi / c.

For the limit take a y at which the distribution of V doesn't jump, and j = y N\* rounded up. If N\* grows without limit, the law of large numbers gives D(j) -> P(V <= y), and (a) gives c y N\* <= D(j). So c N\* ends at most at P(V <= y) / y, for every y. (If N\* stays bounded, c N\* goes to 0, which the first claim allows only for phi = 0.) ∎

**(d)** If the places thin out steadily toward the end of the list (the density f of U = 1 - V never rises), only the last place counts: the whole list is best exactly if P(R = N) = E U^(N-1) >= c, and phi = f(1).

*Proof.* P(R = k) = E f(β) / N, where β has the Beta(k, N - k + 1) distribution, which moves up with k. So the chances never rise along the list, D(j) >= j P(R = N), with equality for j = 1. ∎

**When it can fail.** The condition on the order isn't empty. A word search gives a word less weight when more notes contain it. Take the message "auth parser", let the needed note be "auth auth", and let "parser" and "auth auth auth" arrive after it. Then the whole list is best with one note, not with two, and best again with three. On real file names this was rare: a new note brought the needed one closer to the end in 1.5% of 5,556 steps, and in 125 tests of growing memories the whole list never became best a second time.

**The wrong moment.** Let B(N) be the smallest bill at size N. B never falls when notes are added. Whoever keeps the notebook at N >= N\* pays at most N / N\* times B(N): c N = (N / N\*) c N\* = (N / N\*) B(N\*) <= (N / N\*) B(N). Whoever switches too early, at N <= N\*, to the list that is best just above the switch, pays at most (N\* + 1) / N times B(N). ∎

## Theorem 2: needs that nobody notices

Call a need *blind* if, given everything that the engine sees, the needed note is equally likely to be each of the N notes. Let a share h of all needs be blind. Then for every engine and every length

    C(K) >= min(c N, h).

So no engine beats the notebook up to h / c notes, and every engine has an end share of at least h.

*Proof.* A blind need is missed with chance 1 - K/N whatever the engine does. So C(K) >= c K + h (1 - K/N). That is a straight line in K with the values h at K = 0 and c N at K = N, and a straight line is smallest at one of its ends. The last j places hold at least h j / N of the needs. ∎

## Theorem 3: how the best list grows

For a large memory write x = K / N and let F be the distribution function of U with a falling, smooth density f. Beyond the switch the best share solves f(x) = c N (if c N is above the largest value of f, show nothing). With the steepness g = - x f'(x) / f(x)

    c K* = x f(x) <= F(x),        d ln K* / d ln N = 1 - 1/g.

So the best list always grows more slowly than the memory; for f(u) = A u^(-g) it grows like N^(1 - 1/g).

*Proof.* The bill c N x + 1 - F(x) has its minimum where its derivative is 0, because f falls. For a falling f, x f(x) is at most the area F(x). From ln N = ln f(x) - ln c follows d ln N = - g d ln x, and ln K* = ln N + ln x. ∎

A rule without curves: x f(x) is the gain in hit rate when the list gets longer by the factor e. So **K\* = (gain in hit rate per doubling of the list) / (0.69 c)**. And always: c K\* <= H(K\*), because the bill of the best list isn't larger than that of no list.

## Theorem 4: the list that stops growing

Let every doubling of the list find the same additional share of the needs. In formulas: the needed note stands at place k with chance A / k for k1 < k <= N, and at each of the first k1 places with chance at least A / k1. Let A / c >= k1.

**(a)** The list of min(N, A / c rounded down) headlines is a best list. So, at every size of the memory for which this holds,

    N* = K* = A / c.

*Proof.* The k-th headline changes the bill by c minus the chance of place k. Up to place k1 this chance is at least A / k1 >= c. Behind it, it is A / k, which is at least c exactly if k <= A / c. So the bill never rises up to that length, and it rises from there on. ∎

The switch and the length afterwards are the same number: the plain file never moves, it stops growing. Its headlines cost c K* = A, a share A of what knowing nothing would cost.

**(b)** Let the memory be q = c N / A times larger than that, q >= 1. The whole list costs A q. The best list costs A (1 + ln q), give or take the price c of one headline. So a file that never stops growing costs about

    q / (1 + ln q)

times the best list.

*Proof.* Let x = A / c = N / q and K = x rounded down. The whole list costs c N = A q. The best one costs c K + A (1/(K+1) + ... + 1/N). The sum in brackets is at most ln(N / K) = ln q + ln(x / K) and at least ln((N+1)/(K+1)) >= ln q - ln((K+1)/x). With ln(1 + t) <= t and A = c x, the best list costs at most A (1 + ln q) + c (x - K)²/K and at least A (1 + ln q) - c. ∎

**(c)** If the rule of (a) gives a best list for every price with A / c >= k1, then the chance is A / k at every place k > k1.

*Proof.* At A / c = k the list of k headlines is best, so its last headline is worth its price: chance at least c = A / k. At A / c just below k the list of k - 1 is best, so the chance of place k is at most c, which tends to A / k. ∎

A list that is wrong by a factor q costs A (q - 1 - ln q) misses per need more than the best one: c times the added length, that is A (q - 1), minus the added hits A ln q. For A = 0.2: 0.06 if it's twice too long, 0.04 if it's half as long as it should be. ∎

A = 0.20 was measured (each doubling finds 0.69 A = 14% of the needs). Zipf's law, a chance like one over the rank, would give A = 1 / (ln N + 0.58): 0.22 for 50 notes, 0.13 for 1,000.

**Another example.** If the need for a note falls with its age like age^(-d) with 0 < d < 1, and all sessions add notes at the same pace, sort by age: f(u) = (1 - d) u^(-d). Then phi = 1 - d, N* is about (1 - d) / c, and above it K*/N = (N*/N)^(1/d). Here the best list even gets shorter while the memory grows.

## Theorem 5: two prices

A headline that is the same in every session can stay in the cache between sessions and costs b p0; one that is chosen for this session costs b p1. Let π(X) be the chance that a note is needed, given what the engine sees, and τ = b p1 / M. The smallest expected bill: pin the note exactly if the mean of min(1, π(X) / τ) is above p0 / p1; show a note that isn't pinned exactly if π(X) > τ.

*Proof.* The bill is a sum over notes. A pinned note costs b p0. Any other note costs the smaller of b p1 and π(X) M, on average b p1 E min(1, π(X) / τ). ∎

## Learning the length

Let n earlier sessions be independent and follow the same law as the next one, with at most m needs per session. Then with chance 1 - δ the length that was cheapest in the past costs at most 2 m M sqrt(ln(2m/δ) / (2n)) tokens more than the truly best length.

*Proof.* For the i-th need of a session, the share of past sessions with a place above K is off by at most ε for all K at once, except with chance 2 exp(-2 n ε²) (Massart 1990). Add this up over m needs; the bill of every length is then off by at most m M ε, and the length that looks best is at most twice that worse than the best one. ∎
