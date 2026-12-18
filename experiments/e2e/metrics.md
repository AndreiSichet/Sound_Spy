# Sound Focus and the assistant in noise

40 prompts of the owner (quiet take, session 20261216-113947-202b), 3 different noises per prompt, kind and ratio; 1480 recordings, 656 different texts answered by Qwen3.5 4B. 27 prompts have a checkable answer.

| speech to noise | word error rate: raw microphone | word error rate: enhanced, 10 dB | word error rate: enhanced, 20 dB | right way: raw microphone | right way: enhanced, 10 dB | right way: enhanced, 20 dB | right answer: raw microphone | right answer: enhanced, 10 dB | right answer: enhanced, 20 dB |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.4 % | 0.4 % | 0.4 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| all noises, -5 dB | 28.6 % | 21.7 % | 25.3 % | 86 % | 89 % | 88 % | 67 % | 76 % | 73 % |
| music, -5 dB | 9.6 % | 5.8 % | 6.5 % | 96 % | 97 % | 96 % | 88 % | 91 % | 89 % |
| people talking, -5 dB | 43.4 % | 39.4 % | 47.0 % | 75 % | 82 % | 79 % | 54 % | 62 % | 57 % |
| the owner's music, -5 dB | 32.9 % | 20.0 % | 22.3 % | 88 % | 89 % | 88 % | 59 % | 75 % | 73 % |
| all noises, +0 dB | 8.6 % | 6.9 % | 6.9 % | 95 % | 97 % | 96 % | 89 % | 91 % | 90 % |
| music, +0 dB | 2.7 % | 2.1 % | 2.2 % | 98 % | 98 % | 100 % | 98 % | 98 % | 98 % |
| people talking, +0 dB | 11.3 % | 10.5 % | 10.6 % | 93 % | 96 % | 95 % | 83 % | 85 % | 88 % |
| the owner's music, +0 dB | 11.6 % | 8.2 % | 7.7 % | 94 % | 96 % | 94 % | 86 % | 89 % | 84 % |
| all noises, +5 dB | 2.6 % | 1.8 % | 2.3 % | 99 % | 100 % | 99 % | 95 % | 96 % | 95 % |
| music, +5 dB | 1.9 % | 0.9 % | 0.9 % | 98 % | 100 % | 100 % | 99 % | 99 % | 98 % |
| people talking, +5 dB | 2.8 % | 2.4 % | 3.0 % | 99 % | 100 % | 99 % | 94 % | 95 % | 95 % |
| the owner's music, +5 dB | 3.2 % | 2.0 % | 3.0 % | 98 % | 99 % | 99 % | 94 % | 95 % | 93 % |
| all noises, +10 dB | 0.9 % | 0.7 % | 0.9 % | 100 % | 100 % | 100 % | 98 % | 98 % | 98 % |
| music, +10 dB | 0.5 % | 0.5 % | 0.7 % | 100 % | 100 % | 100 % | 99 % | 99 % | 99 % |
| people talking, +10 dB | 0.7 % | 0.5 % | 0.6 % | 99 % | 100 % | 100 % | 98 % | 99 % | 98 % |
| the owner's music, +10 dB | 1.4 % | 1.1 % | 1.4 % | 100 % | 100 % | 100 % | 98 % | 98 % | 99 % |

What the enhancement changes (enhanced, 10 dB, against the raw microphone), in percentage points, with 95 % intervals; **bold**: the interval does not contain 0. Fewer word errors, more right ways and answers are better.

| speech to noise | word errors | right way | right answer |
|---|---|---|---|
| clean | +0.0 (+0.0 … +0.0) | +0.0 (+0.0 … +0.0) | +0.0 (+0.0 … +0.0) |
| all noises, -5 dB | **−6.9** (−9.6 … −4.1) | **+3.3** (+0.3 … +6.4) | **+9.1** (+3.7 … +14.4) |
| music, -5 dB | **−3.8** (−6.8 … −1.3) | +0.8 (+0.0 … +2.5) | +3.7 (−1.2 … +9.9) |
| people talking, -5 dB | −4.0 (−12.2 … +4.7) | **+7.5** (+0.8 … +15.0) | +7.4 (−3.7 … +18.5) |
| the owner's music, -5 dB | **−12.9** (−19.3 … −7.5) | +1.7 (−5.0 … +9.2) | **+16.0** (+6.2 … +25.9) |
| all noises, +0 dB | −1.6 (−3.9 … +0.3) | +1.4 (+0.0 … +3.1) | +1.6 (−1.2 … +4.5) |
| music, +0 dB | −0.6 (−2.4 … +1.1) | +0.0 (+0.0 … +0.0) | +0.0 (−3.7 … +3.7) |
| people talking, +0 dB | −0.8 (−4.3 … +2.6) | +2.5 (+0.0 … +6.7) | +2.5 (−6.2 … +11.1) |
| the owner's music, +0 dB | **−3.4** (−7.3 … −0.2) | +1.7 (−1.7 … +5.0) | +2.5 (+0.0 … +6.2) |
| all noises, +5 dB | **−0.9** (−1.9 … −0.0) | +1.1 (+0.0 … +3.3) | +0.8 (−1.2 … +2.9) |
| music, +5 dB | −0.9 (−2.6 … +0.0) | +1.7 (+0.0 … +5.0) | +0.0 (+0.0 … +0.0) |
| people talking, +5 dB | −0.5 (−1.4 … +0.4) | +0.8 (+0.0 … +2.5) | +1.2 (−2.5 … +4.9) |
| the owner's music, +5 dB | −1.2 (−2.8 … +0.1) | +0.8 (+0.0 … +2.5) | +1.2 (−2.5 … +4.9) |
| all noises, +10 dB | −0.2 (−0.5 … +0.0) | +0.3 (+0.0 … +0.8) | +0.4 (+0.0 … +1.2) |
| music, +10 dB | +0.0 (+0.0 … +0.0) | +0.0 (+0.0 … +0.0) | +0.0 (+0.0 … +0.0) |
| people talking, +10 dB | −0.2 (−0.6 … +0.0) | +0.8 (+0.0 … +2.5) | +1.2 (+0.0 … +3.7) |
| the owner's music, +10 dB | −0.4 (−1.1 … +0.2) | +0.0 (+0.0 … +0.0) | +0.0 (+0.0 … +0.0) |

Web questions with the real search at +0 dB (run 2026-12-17T23:32; references looked up on 2026-12-17, not checked by the owner):

| prompt | noise | system | heard | right, and a cited page says so |
|---|---|---|---|---|
| 13 | clean | raw microphone | Search the web for the latest NVIDIA driver. | no |
| 13 | clean | enhanced, 10 dB | Search the web for the latest NVIDIA driver. | no |
| 13 | music | raw microphone | Search the web for the latest NVIDIA driver. | no |
| 13 | music | enhanced, 10 dB | Search the web for the latest NVIDIA driver. | no |
| 13 | people talking | raw microphone | Search the web for the latest NVIDIA driver. | no |
| 13 | people talking | enhanced, 10 dB | Search the web for the latest NVIDIA driver. | no |
| 14 | clean | raw microphone | Who won the last Formula 1 race? | no |
| 14 | clean | enhanced, 10 dB | Who won the last Formula 1 race? | no |
| 14 | music | raw microphone | One the less formula one is | no |
| 14 | music | enhanced, 10 dB | You won the last formula 1 race. | no |
| 14 | people talking | raw microphone | One the last from no one means. | no |
| 14 | people talking | enhanced, 10 dB | One the less from no one means. | no |
| 15 | clean | raw microphone | What is the weather in Cluj today? | yes |
| 15 | clean | enhanced, 10 dB | What is the weather in Cluj today? | yes |
| 15 | music | raw microphone | What is the weather in Cluj today? | yes |
| 15 | music | enhanced, 10 dB | What is the weather in Cluj today? | yes |
| 15 | people talking | raw microphone | What is the weather in Queens today? | no |
| 15 | people talking | enhanced, 10 dB | What is the weather in Queens today? | no |
