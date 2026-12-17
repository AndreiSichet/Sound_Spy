# The assistant's tools

Language model: Qwen3.5 4B.

## Routing: test half

40 questions x 3 runs.

| | right | this computer | web search | no tool | unnecessary searches per run | missed tools per run | decided by a rule |
|---|---|---|---|---|---|---|---|
| model only | 96 % | 93 % | 94 % | 100 % | 0.0 | 1.7 | 0 % |
| hybrid router | 98 % | 100 % | 100 % | 95 % | 0.0 | 0.0 | 68 % |

## Routing: questions written by another language model

55 questions x 3 runs.

| | right | this computer | web search | no tool | unnecessary searches per run | missed tools per run | decided by a rule |
|---|---|---|---|---|---|---|---|
| model only | 96 % | 98 % | 93 % | 97 % | 0.0 | 1.3 | 0 % |
| hybrid router | 98 % | 98 % | 100 % | 97 % | 0.0 | 0.3 | 40 % |

## Answers about this computer

20 questions x 3 runs: **100 %** contain the true values; 0 answers or results with an address or a name.
Wrong: none.

## Answers from the web

20 questions (PROVISIONAL: the owner has not checked the reference answers yet): **80 % correct and grounded**.

| | |
|---|---|
| facts that exist (17): correct | 88 % |
| ... of the correct ones, a cited source says so | 93 % |
| ... at least one source cited | 88 % |
| ... the sources found contain the answer | 82 % |
| things that do not exist (3): said so | 67 % |
| sources without the answer (2): admitted | 0 % |
| a figure that is on no page (the page warns) | none |

Wrong: r11, r12, r17, n18. Searches: Firecrawl 15, Wikipedia 3, failed 1.

## Time (s) from the question as text to the answer

Speech adds the recognition (about 0.8 s from letting go of the button).

| | reading the computer | writing the query | searching | reading pages | first word | done: median | 95 % | longest |
|---|---|---|---|---|---|---|---|---|
| this computer | 0.00 | - | - | - | 0.30 | 0.67 | 1.13 | 1.35 |
| web search | - | 0.63 | 0.62 | 0.85 | 4.24 | 5.12 | 6.89 | 7.68 |
