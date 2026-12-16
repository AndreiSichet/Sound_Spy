# Language models on this laptop

65 questions x 3 runs per model; scores in % (higher is better); context 4096 tokens, temperature 0.3, top_p 0.9, at most 600 tokens per answer.

| model | automatic | tech facts | follow-ups | tool routing | "I don't know" | false statements | owner (1-5) | combined |
|---|---|---|---|---|---|---|---|---|
| Bonsai 2 9B | 91 | 97 | 93 | 70 | 100 | 1.7 | - | 91 |
| Qwen3.5 4B **(chosen)** | 95 | 100 | 100 | 77 | 100 | 0.0 | 4.47 | 91 |
| LFM3 1.7B | 90 | 98 | 73 | 80 | 100 | 1.7 | - | 90 |
| Granite 4.1 3B | 95 | 98 | 100 | 80 | 100 | 0.0 | 4.27 | 88 |
| Gemma 4 E2B | 93 | 96 | 97 | 80 | 100 | 0.3 | 4.27 | 87 |
| Qwen3.5 2B | 92 | 97 | 100 | 70 | 93 | 0.3 | 3.53 | 78 |

| model | licence | on the card | whole card (MB) | load (s) | first word, median / p95 (s) | tokens/s | whole answer (s) | words | eligible |
|---|---|---|---|---|---|---|---|---|---|
| Bonsai 2 9B | Apache-2.0 (PrismML) | 100% of 2441 MB | 3143 | 6.5 | 0.34 / 0.35 | 59 | 1.2 | 40 | yes |
| Qwen3.5 4B | Apache-2.0 (Alibaba Cloud) | 100% of 2772 MB | 3395 | 6.8 | 0.23 / 0.25 | 52 | 1.2 | 41 | yes |
| LFM3 1.7B | LFM Open License v1.0 (Liquid AI; free below a yearly revenue limit) | 100% of 1115 MB | 1781 | 4.3 | 0.10 / 0.11 | 124 | 0.9 | 79 | yes |
| Granite 4.1 3B | Apache-2.0 (IBM) | 100% of 2391 MB | 3003 | 5.1 | 0.05 / 0.08 | 68 | 0.5 | 24 | yes |
| Gemma 4 E2B | Apache-2.0 (Google) | 100% of 1430 MB | 2095 | 9.6 | 0.09 / 0.12 | 93 | 0.6 | 36 | yes |
| Qwen3.5 2B | Apache-2.0 (Alibaba Cloud) | 100% of 1328 MB | 1951 | 4.9 | 0.12 / 0.14 | 102 | 0.6 | 44 | yes |
