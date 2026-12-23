# The programs of the exams

They are research programs: short names, long lines, made to run once on one laptop. For everyday use take `notebook_or_search.py` in the main folder. To get the tables of the paper again from the published numbers, take `../from_results.py`; it needs nothing but Python.

These programs start from the raw logs, which are public data sets and are not copied here. They expect to run in a folder with `code/` (these files), `data/` (small results) and `raw/` (downloads), next to two sister projects: `../need` (the table of files used per session, see the project *need-again*) and `../growth` (word search, fixed word vectors and the places of the right documents in libraries, see the project *even-minus-odd*).

Needed: Python 3.11, numpy, scipy, tokenizers, pyarrow; mlx-lm for the reading test.

| step | what it does |
|---|---|
| `fetch_pi.py`, `fetch_prompts.py`, `fetch_al_e.py` | load the public logs, in pieces |
| `extract_pi.py`, `extract_msgs.py`, `first_al.py` | the first message, the calls and the used files of every session |
| `memory.py file OUT SET ...` | replays the projects session by session: at which place did every needed file stand, under eight ways of sorting? |
| `train.py` | the learned chance, from the practice projects only |
| `policy.py prior OUT` | places, needs and prices of the practice projects |
| `exam.py sessions OUT`, `exam_split.py`, `later.py`, `exam.py later`, `exam.py libraries` | the first exam: marks 1 to 13 |
| `one_number.py`, `memory_e.py`, `exam_e.py` | the formula 0.2 / c: practice, and the second exam (marks E1 to E7) |
| `law_e.py` | the file that never stops growing (marks F1 to F5) |
| `pick_data.py`, `pick.py`, `pick_marks.py` | the reading test: does a small model find the right headline? (marks R1 to R5) |
| `switch.py`, `after.py`, `moment.py`, `lengths.py`, `slopes.py`, `dots.py`, `doublings.py`, `rates.py`, `cut200.py`, `cut_curve.py`, `libs_after.py`, `miss.py`, `names.py`, `known_share.py`, `later_words.py`, `lengths_own.py`, `few_needs.py`, `short_notes.py`, `miss_kinds.py`, `end_small.py`, `dots_check.py`, `bills_after.py`, `switch_all.py`, `order_check.py`, `cut_length.py` | looked at afterwards, without marks |
| `theory_check.py`, `stop_check.py`, `examples_check.py` | try to break the theorems |

The marks were written down before each count, and the fingerprints of the programs stand in them: [first exam](../MARKS.md), [second exam](../MARKS_SECOND.md), [endless file](../MARKS_ENDLESS.md), [reading](../MARKS_READING.md), and a [note that was added](../MARKS_ADDED.md). One line of `pick.py` was changed after its marks, before the real run, because the program worked out the same question 16 times. The comment in the program says so. `exam_split.py` computes the 90% ranges from 100 instead of 400 draws; that was changed after sealing, to save time.
