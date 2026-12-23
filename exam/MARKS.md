# Marks for the exam of "Notebook or Database?" (paper: notebook)

Written December 22, 2026, 21:45, before any need, place or bill of an exam project and any place of an exam library was computed or looked at.

**What I had seen of the exam data before:** numbers of projects and sessions, file sizes, that the programs load them, and one first message each of `tm-pine-of-glass` and `tm-pi-for-excel` (metadata check). Nothing was counted.

## What is tested

An agent works on a project session after session. A **note** = one file that an earlier session of the project used. A **need** = a note that the present session uses again. At the start of a session an engine sorts the N notes; the headlines (file names) of the first K go into the prompt.

- bill of a session = b p K + M (needs whose note stands behind place K), in tokens of fresh input; p = 1.25 + 0.1 (T - 1), T = model calls of the session (cached input costs a tenth, a cache write 1.25 times). b = 20 tokens per headline, M = 10,000 tokens per missed need unless said otherwise.
- u = (place - 1/2) / N; **end share** = smallest value of (share of needs with u > x) / (1 - x) over x = 0 ... 0.75. The theorem says: the whole list is best as long as N < N* = end share x (M x needs per session) / (b p).
- engines: `words` (BM25, first message against file names), `static` (word vectors), `last` (last used first), `times` (most used first), `base` (sum over earlier uses of (sessions ago)^-1/2), `like` (use in earlier sessions weighted by the squared similarity of their first messages), `fusion` (reciprocal ranks of words, static, last, times), `chance` (logistic regression on 11 columns, trained on the practice projects only).
- **the rule:** K = N x with the x that makes (price of a headline in misses per need) N x - F(x) smallest; F = places u of the needs of earlier sessions of the same project, mixed with 20 needs' worth of the practice projects; price and needs per session = averages of the earlier sessions, mixed with 3 sessions of the practice projects. It never sees the present or a later session.

**Practice** (used to build everything): pi-mono (626 sessions), tm-pi-mono (150), 34 AgentLogs projects of stretch al_a (2,497 sessions). **Exam, local agents:** pi-web, tm-pi-extensions, tm-pi-for-excel, tm-pine-of-glass, tm-pinet. **Exam, cloud agents:** all AgentLogs projects of the stretches al_b, al_c, al_d, al_e that the shared table (next/need) holds when the exam starts, at least 30 projects. Needs count when the memory holds at least 20 notes. Text engines are judged on sessions whose first message is known.

**Libraries** (next/growth/ranks): practice scifact and cqa_webmasters (6 pairs), exam all other pairs of library and engine. Prices c = 0.0003, 0.001, 0.003, 0.01, 0.03 misses per headline. Pairs without the full order (MS MARCO, first 1,000 only) count for marks 10 to 13 only where the best list is shorter than half of the known depth.

## Marks

| no. | mark | passes if | practice | what I expect |
|---|---|---|---|---|
| 1 | search with the first message is nearly blind | end share of `words` at least 0.50, local and cloud | 0.92 / 0.78 | pass |
| 2 | the history of use sees more | end share of `base` at most 0.35, local and cloud | 0.13 / 0.23 | pass |
| 3 | the engine isn't bad, the question comes too early: same needs, asked again just before the file is opened (last message, words and commands of the last three calls) | end share of `words` at most half of that at the start, local projects together | 0.19 against 0.92 | pass |
| 4 | the end share of `words` stays when the memory grows | value for more than 300 notes / value for 50 to 300 notes between 1/1.5 and 1.5, local and cloud | 1.36 / 0.93 | close |
| 5 | the rule with `base` beats the cheapest of four simple lists (everything, nothing, `base` with K = 20, `last` with K = 20) | mean bill lower, local and cloud | 0.64 / 0.96 | pass |
| 6 | the same at M = 3,000, 30,000 and 100,000 | lower in at least 5 of 6 cases, never more than 5% higher | 6 of 6 | pass |
| 7 | the rule is close to the best single K of each project in hindsight | at most 10% above, local and cloud | 1.01 / 1.03 | close |
| 8 | a learned chance with the threshold b p / M beats the rule with `base` | mean bill lower, local and cloud | first project only: 1.06 | open |
| 9 | explicit questions almost never put the right document at the end | end share at most 0.10 in 90% of the full pairs, median at most 0.04 | max 0.05, median 0.01 | pass |
| 10 | best list of a library forecast from a random half (same shape, double price) | cost at most 1.05 times the best list in 95% of the cases, mean at most 1.02 | max 1.03, mean 1.01 | pass |
| 11 | the best list grows slower than the library | K* of the whole / K* of a random half: median at most 1.5, below 2 in 90% of the cases with K* at least 5 | median 1.06, 100% | pass |
| 12 | slope rule: K* = (gain in hit rate per doubling of the list) / (0.693 c) | within a factor of 1.5 in 80% of the cases with K* at least 5 | 92% | close |
| 13 | always 20 results is expensive | mean cost at least 1.15 times the best list | 1.32 | pass |

Counted by code/exam.py. Reported without a mark: N* for real prices, all other engines, single projects, all kinds of items, hits at 1 to 100, 90% ranges (resampled projects for the cloud, sessions for the local agents).

If a mark is missed, the paper says so in its main text. If a program error turns up, the correction gets written here with the time, and both results are reported.

## Programs (SHA-256)

- code/memory.py: cc6874a5fc3e59be4983f0e8bdd8736d873b5191eaf56b9c48161e7414dba0c7
- code/needs.py: 1536cf2a61297a02f05e8bee83d8d6422e1daadf4e56a55fe637e1a396ea9134
- code/shares.py: 788505d58de79a24c4e771e03104516b195840b88e4d9841e33ed59fdf0ff47e
- code/policy.py: a6d812d7c4f8ef12a1ff68442d58699f7c5807049e3890b7ad9f31366984f65b
- code/later.py: 574b732db05091ff689735502d58f4a357d6c392a8e0aa9df5cc071645bf39f5
- code/libraries.py: 658c4ecb83ff44d5a2840b3ed2afcdf472af290a772fa426a9289e5a430995b7
- code/train.py: b2d72a0591cf75302ab7677d640749c1332094666dc18ba2651a4218358fb4b4
- code/first_al.py: 5fa638c9301822e76196111e7b9f306875c7985a3e7d94126938996e588abed6
- code/exam.py: 66dcc102f6eb882c45c790d341b48a5ca5c217604c9c0414ca96f4b303c4410d
- data/weights.json: e5f7311c54cd48078ed6ecbdc6ad5bfb13e93a56c5842fce470672824a79ec73

`data/prior.json` (places, prices and needs per session of the practice projects) is made by `policy.py prior` before the exam starts; its hash is added below then.
