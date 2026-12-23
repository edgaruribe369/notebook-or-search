# Marks for a second exam: one number instead of a curve

Written December 22, 2026, 22:23 PST, before any session of the new stretch was loaded. Nothing below may change after the commit.

## Where the idea comes from
It came AFTER the first exam (marks.md) was counted, while looking at how the best length changes with the size of the memory. If every doubling of the list finds the same additional share of the needs, the density of the places is f(u) = A / u, and Theorem 3 says: the best list has K* = A / c headlines whatever the size of the memory, and the switch lies at the same number, N* = A / c. So the plain file would grow until it has A / c lines and then simply stop growing.

**The one-number list:** show min(N, A s M / (b p)) headlines, sorted by past use (*base*). s = needs per session and p = price factor are the means over the earlier sessions of the project, mixed with three sessions' worth of the practice projects. b = 20. **A = 0.20**, chosen on the practice projects alone (two groups, four prices; smallest mean excess, 0.9%; every A from 0.14 to 0.30 stays below 4%). Nothing else is fitted.

## What I have already seen
- Practice: the one-number list costs 0.994, 1.024, 1.006, 1.002 (local) and 1.001, 0.996, 1.001, 1.039 (cloud) times the sealed learning rule at M = 3,000, 10,000, 30,000, 100,000.
- First exam, looked at afterwards: c K* of classes of sessions (one project, sizes within a factor of 2) has the median 0.21 (half of them 0.16 to 0.27); the slope of ln K* against ln N inside single projects is 0.03 (local) and 0.03 (cloud); on practice it is -0.09 and -0.40.
- Of the new stretch: nothing but its place in the table of sessions.

## New data
The fifth stretch of AgentLogs (sessions 195445 to 201140 of its table, parts 161 to 165). The author of next/need chose it together with the other four from the table of sessions alone, and dropped it when their download limit was reached. Nobody has counted it. Only projects with a complete history (98 of 100 sessions) and at least 20 conversations. Same extraction, same replay, same prices as before (only the folder differs).

## Marks (M = price of a miss in tokens)
Main mark: E1.

- **E1.** M = 10,000: the one-number list costs at most 1.03 times the bill of the sealed learning rule.
- **E2.** The same at M = 3,000, 30,000 and 100,000: at most 1.06 each.
- **E3.** M = 10,000: cheaper than the best of the four simple lists (everything, nothing, last 20, base 20); the whole 90% range (projects drawn again) below 1.
- **E4.** The A that would have been best in hindsight at M = 10,000 lies between 0.12 and 0.30.
- **E5.** Inside single projects the best length grows with a power of the size below 0.5; the whole 90% range below 0.5.
- **E6.** The best lists of all classes spend a share c K* between 0.14 and 0.28 (median).
- **E7.** The end shares repeat: words at least 0.50, base at most 0.35.

Reported in any case: fixed lists of 50 and 100 sorted by past use, the best list of every project in hindsight.

## Order
`fetch_al_e.py 161 162 163 164 165`; next/need/code/al_part.py and al_merge.py (unchanged) inside raw/al_e; `memory_e.py first`; `memory_e.py places` (writes places, prints no result); `exam_e.py exam_e` prints the marks.

## Fingerprints (sha256)
```
ef29f6b50173ef0f76c087ccac2ce816374ac23717fe316e9a5dd1b8cc24496a  code/exam_e.py
3c86c131cda75978c47ebbd4ce474eacef8046f736026909ac66cb2cc88c65c4  code/memory_e.py
9d75f8963d551ceb64aa7b7e7405bbd945643662520f6da5a48fdf8f310d62b6  code/fetch_al_e.py
a8f3ebde99b33425880cdc32a40279672d7fa7854f2a7a8438eb1675839f6702  code/one_number.py
cc6874a5fc3e59be4983f0e8bdd8736d873b5191eaf56b9c48161e7414dba0c7  code/memory.py
a6d812d7c4f8ef12a1ff68442d58699f7c5807049e3890b7ad9f31366984f65b  code/policy.py
788505d58de79a24c4e771e03104516b195840b88e4d9841e33ed59fdf0ff47e  code/shares.py
5fa638c9301822e76196111e7b9f306875c7985a3e7d94126938996e588abed6  code/first_al.py
7c1e0c8e57fe5bc72002ea1b724118be539cd024e83183ae174c69637d0abe54  data/prior.json
e5f7311c54cd48078ed6ecbdc6ad5bfb13e93a56c5842fce470672824a79ec73  data/weights.json
0753217c135022fd63b5a5d3c4c9c96bcd01b86401f48592e2e7506ee3dbf11c  ../need/code/al_part.py
0bdb12ddfa715a808e6c25391e34b9ba26de0c0b122442c43795337f784aedee  ../need/code/al_merge.py
50e21b38230808ade9e50b68f8fc75b921276a4ea732f2a43cf0bbf69606be07  ../need/code/extract.py
f6b8805c6b5db80ae6609e2bfdf6b096d5805c5fc37dcf34edd651a4b9280e63  ../need/code/items.py
```
