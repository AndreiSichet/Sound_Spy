# The assistant's tools

Language model: Qwen3.5 4B.

## Routing: development half (the rules were tuned on it)

40 questions x 3 runs.

| | right | this computer | web search | no tool | unnecessary searches per run | missed tools per run | decided by a rule |
|---|---|---|---|---|---|---|---|
| model only | 98 % | 100 % | 92 % | 100 % | 0.0 | 1.0 | 0 % |
| hybrid router | 100 % | 100 % | 100 % | 100 % | 0.0 | 0.0 | 70 % |

## Routing: test half

40 questions x 3 runs.

| | right | this computer | web search | no tool | unnecessary searches per run | missed tools per run | decided by a rule |
|---|---|---|---|---|---|---|---|
| model only | 96 % | 93 % | 94 % | 100 % | 0.0 | 1.7 | 0 % |
| hybrid router | 100 % | 100 % | 100 % | 100 % | 0.0 | 0.0 | 68 % |

## Routing: questions written by another language model

55 questions x 3 runs.

| | right | this computer | web search | no tool | unnecessary searches per run | missed tools per run | decided by a rule |
|---|---|---|---|---|---|---|---|
| model only | 96 % | 95 % | 93 % | 100 % | 0.0 | 2.0 | 0 % |
| hybrid router | 98 % | 95 % | 100 % | 100 % | 0.0 | 1.0 | 40 % |

## Answers about this computer

20 questions x 3 runs: **100 %** contain the true values; 0 answers or results with an address or a name.
Wrong: none.

## Answers from the web

20 questions (references checked by the owner on 2026-12-17): **95 % correct and grounded**.

| | |
|---|---|
| facts that exist (17): correct | 94 % |
| ... of the correct ones, a cited source says so | 100 % |
| ... at least one source cited | 94 % (94 % by the model itself) |
| ... the sources found contain the answer | 94 % |
| things that do not exist (3): said so | 100 % |
| sources without the answer (0): admitted | - |
| a figure that is on no page (replaced) | none |

Wrong: r17. Searches: Firecrawl 19.

## Time (s) from the question as text to the answer

Speech adds the recognition (about 0.8 s from letting go of the button).

| | reading the computer | writing the query | searching | reading pages | first word | done: median | 95 % | longest |
|---|---|---|---|---|---|---|---|---|
| this computer | 0.00 | - | - | - | 0.30 | 0.67 | 1.13 | 1.35 |
| web search | - | 0.92 | 0.63 | 0.87 | 3.53 | 4.44 | 6.57 | 6.59 |
