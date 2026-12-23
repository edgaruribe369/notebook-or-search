# Marks for the law itself: what does a memory file cost that never stops growing?

Written December 22, 2026, 22:55 PST. At this moment three of the five parts of the new stretch (161 to 163) lie on the disk as packed files, unopened; parts 164 and 165 are not loaded yet. No session of it was put together, no place and no bill was counted. Nothing below may change after the commit. The marks E1 to E7 (marks_e.md) stay as they are.

## Why more marks
A strict reader noticed that no mark tests the switch itself: marks 1 to 13 test end shares, bills and the learning rule, E1 to E7 test the length of the list. The reader asked for a mark of the law, with two controls. The formula below was written down after that, and before anything of the new stretch was opened.

## The formula
If every doubling of a list sorted by past use finds the same share 0.69 A of the needs, the best list has A / c lines (switch and length at once). A memory that is q times larger than that costs

    whole list / best list  =  q / (1 + ln q)      for q > 1,      and 1 for q <= 1.

q = (price of the whole list) / (A x price of missing everything). A = 0.20, chosen earlier on the practice projects. **No number is fitted.** Reason: the whole list costs A q, the best list costs A for its lines plus A ln q for the needs that stand behind it.

## What I have already seen (cloud projects; pooled classes of sessions, sizes within a factor of 2)
| | practice (34 projects) | first exam (113 projects) |
|---|---|---|
| F1 share of classes within a factor of 1.25, median of seen / law, number of cells | 90%, 1.04, 20 | 95%, 1.04, 19 |
| F2 largest whole / best for q <= 1; smallest for q >= 3 | 1.03; 1.48 | 1.01; 1.41 |
| F3 classes inside single projects within a factor of 1.5, median | 91%, 1.10 (47 classes) | 90%, 1.07 (160 classes) |
| F4 mean error of the law / of the control | 0.191 / 0.326 = 0.59 | 0.172 / 0.240 = 0.71 |
| F5 one-number list / fixed 50 M / 10,000 lines | 0.946 | 0.989 |

For the local projects (memories up to 5,000 notes) the law is too low by about a quarter (median of seen / law 1.18 and 1.26), and F1 and F2 would be missed there. The paper says so. The new stretch holds cloud projects only.

## Marks (new cloud projects, classes with at least 20 sessions and 300 needs, or 5 sessions and 60 needs inside a single project)
Main mark: F1.

- **F1.** All classes with q > 1 at M = 3,000, 10,000, 30,000 and 100,000: seen / law within a factor of 1.25 in at least 80% of them, median between 0.90 and 1.15.
- **F2.** The switch: the whole list costs at most 1.05 times the best list in every class with q <= 1, and at least 1.25 times in every class with q >= 3.
- **F3.** Classes inside single projects at M = 10,000 with q > 1: within a factor of 1.5 in at least 80% of them, median between 0.85 and 1.25.
- **F4.** Control: the same formula with a switch at 50 M / 10,000 notes for everybody, blind for needs and prices of the project. Over all classes inside single projects and all four prices the law's mean |ln(seen / law)| is below 0.75 times that of the control.
- **F5.** Bills: the one-number list costs less than a fixed list of 50 M / 10,000 lines for everybody (mean of the four ratios below 1).

Reported in any case, without a mark: a fixed list of 60 lines at all four prices.

## Order
`law_e.py exam_e` after `memory_e.py places` (see marks_e.md) and after `exam_e.py exam_e`.

## Fingerprints (sha256)
```
2f1e487989b0287ca011ebff036c033a26854e2630a24b5b571c6c5fb25890f1  code/law_e.py
66dcc102f6eb882c45c790d341b48a5ca5c217604c9c0414ca96f4b303c4410d  code/exam.py
a6d812d7c4f8ef12a1ff68442d58699f7c5807049e3890b7ad9f31366984f65b  code/policy.py
788505d58de79a24c4e771e03104516b195840b88e4d9841e33ed59fdf0ff47e  code/shares.py
7c1e0c8e57fe5bc72002ea1b724118be539cd024e83183ae174c69637d0abe54  data/prior.json
```
