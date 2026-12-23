# Marks for the reading test of "Notebook or Database?" (paper: notebook, second file of marks)

Written December 22, 2026, 21:51, before any language model read any of these lists. Known: where word search and word vectors put the right headline (data/pick_engines.json), and that the program runs (16 easy questions of another forum with a model of half a billion weights on the processor).

**Question.** The law counts a headline that is shown as found. Does a small language model (Qwen3-4B, 4 bits, no thinking) really pick the right headline out of a list?

**Part A, forum (explicit questions).** 512 older questions of the forum cqa_unix (notes that quote the newer title are left out); 256 newer questions, each with one right note. Headline = first L tokens of the note, L = 4, 8, 16, 32; lists of K = 8, 32, 128, 512, the smaller lists are parts of the big one. 16 cells, the same 256 questions in each.
**Part B, files (moments of need).** 512 files of the project pi-mono with their paths as headlines; 104 moments at which an agent was about to open one of them (each file once); the question = last message of the person and the agent's words and commands of its last three calls. The name of the file doesn't stand in it. K = 8, 32, 128, 512.
**Searched lists.** The same questions, but the model sees only the 20 best of the 512 notes by word search and word vectors together (forum with L = 16, and files). The right one is among them for 189 of 256 (forum) and 33 of 104 (files).

Success = the mark of the right note gets the highest score among all marks of the list.

| no. | mark | passes if | what I expect |
|---|---|---|---|
| R1 | success depends only on (information of the headline) - log2 K | the 16 success rates of part A follow 1 / (1 + 2^(slope (log2 K - I(L)))) with 5 fitted numbers, root mean square error at most 0.05 | open |
| R2 | longer headlines carry more information | I(4) < I(8) < I(16) < I(32) | close at the end |
| R3 | reading beats searching at the moment of need | part B, all 512 shown: right more often than the best engine puts the right file first (3 of 104) | pass |
| R4 | at the moment of need the whole list beats the searched one | part B: all 512 shown better than the 20 searched ones | open |
| R5 | with explicit questions searching costs almost nothing | part A, L = 16: searched list at most 0.05 worse than all 512 | pass |

Counted by code/pick_marks.py. If the time runs out, the cells that are missing are named and the marks that need them stay open.

## SHA-256

- code/pick.py: 543e68bfe1c15ae9738c579596b24cf1910a091e922ea336f56446450461cdce
- code/pick_data.py: 1280a81afd64b3a1ce26f0c6e4d4328a2ef35bfc69da8c71ddd42f34a7dfb87d
- code/pick_marks.py: eb05da810d7e1e8a810c4fa07a96a3b842cffacef99a562f2ff0633bf15abc58
- raw/pick.json: 14a29d6d66d10effbab26ea75ad9922951d7ec7bba95f2c432a3322f19b8e5bb
- data/pick_engines.json: 792d5b8272f9c67b0a422ca8d1d80b06aee9612a9c83d196684c24bb76902778
