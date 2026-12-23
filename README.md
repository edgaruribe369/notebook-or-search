# notebook-or-search

> **Status, December 23, 2026: working draft, not peer reviewed.** The theorems, the program, two exams and a reading test with a small model are done. 25 of 30 marks that we had sealed before the runs were met; the five misses are named below.

**Should the memory of an agent be a plain file that it always reads, or a database that it searches?** And at how many notes should you switch?

Both are the same thing with one knob. Sort the notes, show the headlines of the first K, let the agent look up the rest. K = all is the plain file. A small K is the database. This program finds the cheapest K for your own agent.

The short answer from 148 public projects of agents that write software: **the plain file shouldn't move, it should stop growing.** Think of a table of contents, not of a book. Sort it by past use (often and recently), and keep it at

    0.2 * needs * miss / (headline * price)   lines

- `needs`: how many of its notes a session uses (7 to 12 in our projects)
- `miss`: what it costs, in tokens, when the agent has to find something out again (about 10,000 in our logs)
- `headline`: tokens per line (20)
- `price`: how often a line is paid for in one session: 1.25 + 0.1 for every further call of the model (15 for 140 calls)

Or look at one line at a time: with these prices it pays for itself if its note is needed at least once in about 35 sessions (`miss / (headline * price)`).

For our agents that's 44 lines (cloud) and 89 lines (own computer), whether the project has 100 notes or 4,000. Until then the file simply holds everything, and you need no database. If you don't know your numbers, start with 60 lines: at 10,000 tokens per miss that cost only 3% to 7% more than a learned length. (With a small model, a few billion weights, keep it at about 32: it overlooks lines in long lists, see [below](#results).)

**And if it never stops growing?** A file that is q times too long costs about `q / (1 + ln q)` times the best one: 3 times too long, 1.4 times the price; 10 times, 3 times; 30 times, 7 times.

![What a file costs that never stops growing: the law and real projects](paper/endless-file.png)

## Use it

Nothing to install, plain Python 3.8 or newer.

```
python notebook_or_search.py rule --needs 7 --calls 140              # the formula above: 46 lines
python notebook_or_search.py places examples/log.csv > places.csv    # where did the notes stand that were needed again?
python notebook_or_search.py advise places.csv --calls 34            # the answer for your own memory, with error bars
python notebook_or_search.py show examples/log.csv --calls 34        # the list itself, best headline first
```

The log has one row per use, oldest session first: `session,note`. (If a session used no note, leave `note` empty.) The example is a real project with 150 sessions and 1,178 files, as numbers only. `advise` prints:

```
589 needs in 149 sessions, 4.0 per session. A headline costs 91 tokens per session, a missed note 10,000.
The end of the list is 0.15 times as full as by pure chance (90% range 0.10 to 0.20).
Show everything as long as there are at most about 59 notes (90% range about 39 to 78).
With 1,166 notes: show the first 121 headlines (90% range 85 to 163) and let the agent search for the rest.
Tokens per session, headlines plus missed notes:   nothing 39,530   5: 38,427   20: 34,729   100: 30,390   121: 29,802   everything 106,106
The end of your list gets emptier while the memory grows (0.18 in the smaller half of your sessions, 0.11 in the larger one). So the switch comes later than calculated from all of them: nearer to 85 notes.
In short: keep the 121 lines that were used most often and most recently, and as long as there are fewer notes, keep them all.
```

If you have your own search engine, write down for every needed note at which place it stood: `session,place,notes`. `advise` takes that, too (`--kind message` if the list was sorted by similarity to the task).

## Why there is a law

One more line costs c = headline * price / (needs * miss), measured in missed notes. It's worth that as long as the needed note stands exactly there often enough. (This rule is from 1951. It says how many newspapers a newsvendor should order.)

For the *whole* file, only the end of the list matters. As long as new notes neither reorder the old ones nor change what is needed, there's exactly one size up to which showing everything is best, and it's about

    N* = (end share) / c

The *end share* says how full the end of the list is: 1 if needed notes stand anywhere, 0 if never at the end. How good the search is on average doesn't matter. It matters how often it fails completely. And that's what happens when nobody asked: if a share h of the needs is invisible at the start, no search engine beats the file up to h / c notes. The [proofs](docs/PROOF.md) are short.

If every doubling of the list finds the same additional share of the needs, then the switch and the best length are the same number, and that's the formula at the top. (0.2 means: each doubling finds 14% more. We measured that between 16 and 256 lines.)

## Results

**Where do the needed files stand?** 118 projects, 7,110 sessions, 50,413 needed files. First number: agents on a developer's own computer (5 projects). Second: agents that work on pull requests in the cloud (113 projects).

| the list is sorted by | end share | needed files among the first 20 | whole list best up to ... notes |
|---|---|---|---|
| similarity to the first message, words | 0.87 / 0.75 | 9% / 25% | 381 / 166 |
| similarity to the first message, vectors | 0.80 / 0.74 | 10% / 22% | 355 / 166 |
| last used first | 0.14 / 0.24 | 19% / 39% | 48 / 51 |
| most often used first | 0.11 / 0.20 | 25% / 44% | 48 / 44 |
| often and recently used first | 0.11 / 0.20 | 30% / 48% | 47 / 44 |

(The last column is the exact condition. For lists sorted by past use it comes out too small, because most needs were counted in much larger memories. The formula at the top, 44 and 89, fits better.)

Sorted by similarity to the first message, words and vectors alike, the needed files stood almost anywhere. Part of the reason is that the question comes early, and part is that a file name says little: 54% of the needed files on the developers' own computers share no word with the first message. We tried only a word search and simple vectors over file names. An engine that reads the notes themselves may do better. Sorting by past use works from the start.

**What does the right length save?** Tokens per session for shown headlines and missed notes, in sessions that start with more than 200 notes (own computer: 493 sessions of 5 projects, cloud: 2,923 sessions of 67 projects):

| a miss costs | 3,000 | 10,000 | 30,000 |
|---|---|---|---|
| no list at all | 39k / 26k | 131k / 85k | 394k / 256k |
| first 200 lines, in the order of writing | 88k / 85k | 164k / 111k | 382k / 184k |
| 200 lines, last used first | 69k / 78k | 100k / 88k | 191k / 117k |
| 200 lines, often and recently used first | 64k / 78k | 84k / 86k | 142k / 109k |
| **the formula above** | **34k / 22k** | **79k / 55k** | **142k / 102k** |
| its length in lines | 24 / 13 | 79 / 44 | 233 / 129 |

**A file that is cut after its first 200 lines should not be in the order of writing.** In memories with more than 200 notes, the first 200 lines held 17% and 57% of the needed files; 200 lines sorted by past use held 78% and 87%. By our bill the first 200 lines begin to be better than no file at all when a miss costs 24,600 and 15,300 tokens. Sorted by past use and shortened by the formula the file costs 45% to 74% less, at all three prices. (Notes are files that were used before, and nobody tidied the list. A file that is kept in order will do better.)

**The formula came after the first exam, so we tested it in a second one**: 30 new projects with 2,030 sessions and 10,412 needs, opened only after 12 marks were sealed. At 10,000 tokens per miss the formula cost 1.004 times the bill of a rule that learns the whole curve from the project's past, and 4% less than the best of four simple lists. All 7 marks of the formula were passed. For comparison, 60 lines for everybody cost 1.69, 1.07, 1.06 and 1.80 times that bill at 3,000, 10,000, 30,000 and 100,000 tokens per miss. The law for the endless file passed 4 of its 5 marks: it was right within a factor of 1.25 in 79% of the classes of sessions (80% needed).

**Per project** (list sorted by past use): the formula puts the switch at 55 notes in the median, for 80% of the projects between 29 and 91. Whoever never stops pays 1.8 times as much as necessary in the median, and up to 8.9 times. Hitting the moment exactly isn't important: one sensible fixed length from the start was just as good.

**Libraries with explicit questions** (63 pairs of a library and a search engine): here the end of the list is empty, and a search is right almost from the start. A fixed list of 20 results cost 31% more than the best length on average.

**Can a small model find the line that it sees?** The formula counts a line that is shown as found. We gave Qwen3-4B (4 bits) lists of headlines and asked for the right one:

| lines in the list | 8 | 32 | 128 | 512 | 20 from a search |
|---|---|---|---|---|---|
| 256 questions of a forum, headline = first 16 tokens of the post | 73% | 67% | 49% | 19% | 39% |
| 104 moments at which an agent needs a file, headline = its name | 26% | 13% | 4% | 1% | 1% |
| guessing | 12.5% | 3.1% | 0.8% | 0.2% | |

So a small model gets lost in long lists. If you use one, keep the list short (about 32 lines) or put a search in front: with the 20 best results of a search it was right twice as often as with all 512 lines. We didn't measure how well the large models behind coding agents read such lists.

**What we missed.** Mark 8 of the first exam: a trained model that gives every note its own chance didn't beat the simple rule for the local projects (it did for the cloud). Mark F1 of the second exam: 19 of 24 classes lay within a factor of 1.25 of the law for the endless file, and we had asked for 80%. All five misses are the two classes with the largest memories, where an endless file is even more expensive than the law says. In the reading test three of five marks failed: one curve was to fit all 16 rates of the forum (error 0.062, 0.050 was allowed), and at the moment of need the model with all 512 file names was to beat the best search engine (1 of 104 against 3) and the same model with 20 searched names (1 against 1).

## What it can't do

- Our notes are files that agents used again. Notes like "never push on Friday" leave no trace in a log. If forgetting such a note is expensive, it belongs in the list whatever its rank: a miss that costs ten times as much is worth a line at a tenth of the chance.
- Nobody has run the same agent with both kinds of memory here. We calculated from logs of agents that had no such list.
- 10,000 tokens per miss is a rough figure: the bill of all calls that only look around, divided by the opened files, in four of our data sets (8,800 to 13,800, at 1.25 / 0.1 / 5 for writing, reading and output). A third of it is for searches inside files that the agent already knew. All sizes are proportional to this number. Put in your own.
- At 10,000 tokens per miss a fixed list of 60 by past use is almost as good (3% more expensive in the first exam, 7% in the second). The formula matters when your prices, sessions or needs are different: at 3,000, 30,000 and 100,000 tokens the 60 lines cost 6% to 80% more.
- Agents that write software may not be like yours. That's why the program reads your own log.

## Repeat it

```
python tests/test_notebook_or_search.py       # a few seconds, no packages
python exam/from_results.py                   # the tables of the paper from the numbers in results/, about a minute
```

`results/needs_*.csv` has one row per needed file: at which place it stood under eight ways of sorting, out of how many. `results/projects.csv` has one row per project: needs per session, price, and the rate A (0.2 in our formula) with its 90% range. No names, no texts. The programs of the exams are in [exam](exam), together with the marks that we wrote down before counting ([first exam](exam/MARKS.md), [second exam](exam/MARKS_SECOND.md), [endless file](exam/MARKS_ENDLESS.md), [reading](exam/MARKS_READING.md)).

## What was known before

The rule for the next line is that of the newsvendor (Arrow, Harris and Marschak, 1951). In search it's called the probability ranking principle (Robertson, 1977), and Anderson and Milson (1989) derived human memory from it. The formula that sorts by past use, a sum over 1 / sqrt(time since each use), goes back to Anderson and Schooler (1991). Others have compared both kinds of memory at given sizes, or counted after how many turns a memory pays off (arXiv 2603.04814), or studied how many tools a model should see (2605.24660). When one should say yes to everybody is known in the theory of tests (Pauker and Kassirer, 1980; Drummond and Holte, 2006). New, as far as we found: this threshold becomes a size when a memory grows, the bound for needs that nobody notices, the price of a file that never stops growing, and the measurements. The [paper](paper/notebook-or-search.pdf) has the list.

## License

Programs: Apache License 2.0. Texts, figures and result files: CC BY 4.0. The logs are public data sets: badlogicgames/pi-mono (license "other", see its page), thomasmustier (five sets, MIT), woxQAQ/pi-web (MIT) and risenlab/agentlogs (CC BY 4.0). They aren't copied here.
