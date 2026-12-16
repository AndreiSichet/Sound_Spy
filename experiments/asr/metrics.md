# Speech recognition in noise (test-clean, 300 utterances)

small.en on cuda; chosen: enhanced 10 dB. Word error rate in %, lower is better.

| condition | raw | Baseline | enhanced 10 dB | enhanced 10 dB + gate | enhanced 20 dB + gate | enhanced 30 dB + gate | chosen - raw (95 % interval) |
|---|---|---|---|---|---|---|---|
| clean | 4.2 | 4.3 | 4.1 | 4.2 | 4.3 | 4.8 | -0.2 (-0.3 .. -0.0) |
| music -5 dB | 21.4 | 19.1 | 15.8 | 16.7 | 26.6 | 24.6 | -5.6 (-13.2 .. -1.4) |
| music +0 dB | 10.1 | 11.9 | 9.4 | 10.2 | 11.1 | 12.7 | -0.7 (-1.5 .. +0.0) |
| music +5 dB | 6.8 | 8.0 | 6.6 | 6.9 | 7.1 | 7.8 | -0.2 (-0.7 .. +0.3) |
| music +10 dB | 5.4 | 5.6 | 5.0 | 5.1 | 8.2 | 7.2 | -0.4 (-0.9 .. -0.0) |
| music +20 dB | 4.5 | 4.7 | 4.5 | 4.6 | 6.0 | 8.1 | +0.0 (-0.3 .. +0.3) |
| background -5 dB | 29.7 | 31.8 | 28.1 | 31.7 | 35.8 | 40.4 | -1.6 (-5.4 .. +4.2) |
| background +0 dB | 16.2 | 18.3 | 13.3 | 14.3 | 17.1 | 23.3 | -3.0 (-8.3 .. +0.2) |
| background +5 dB | 8.7 | 9.0 | 8.3 | 8.5 | 9.7 | 11.2 | -0.4 (-0.9 .. +0.0) |
| background +10 dB | 6.1 | 7.0 | 6.0 | 6.3 | 7.3 | 8.6 | -0.0 (-0.4 .. +0.3) |
| background +20 dB | 4.5 | 4.7 | 4.5 | 4.6 | 6.0 | 8.1 | -0.1 (-0.4 .. +0.3) |

Noise alone (no speech): share of results taken for a question (%)

| condition | raw | chosen |
|---|---|---|
| music alone | 1.0 | 0.7 |
| background alone | 5.7 | 4.0 |

Recognition time (chosen): mean 0.30 s, p95 up to 0.53 s, for 6.1 s of audio on average.
