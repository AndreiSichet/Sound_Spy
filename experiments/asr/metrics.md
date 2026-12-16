# Speech recognition in noise (test-clean, 300 utterances)

small.en on cuda; chosen: enhanced 10 dB. Word error rate in %, lower is better.

| condition | raw | Baseline | enhanced 10 dB | enhanced 10 dB + gate | enhanced 20 dB + gate | enhanced 30 dB + gate | chosen - raw (95 % interval) |
|---|---|---|---|---|---|---|---|
| clean | 3.8 | 3.8 | 3.6 | 3.7 | 3.9 | 4.3 | -0.2 (-0.3 .. -0.0) |
| music -5 dB | 21.0 | 18.6 | 15.4 | 16.3 | 26.2 | 24.3 | -5.6 (-13.2 .. -1.4) |
| music +0 dB | 9.6 | 11.5 | 9.0 | 9.8 | 10.8 | 12.3 | -0.6 (-1.4 .. +0.1) |
| music +5 dB | 6.3 | 7.5 | 6.2 | 6.5 | 6.7 | 7.3 | -0.1 (-0.6 .. +0.4) |
| music +10 dB | 5.0 | 5.1 | 4.5 | 4.6 | 7.7 | 6.8 | -0.4 (-0.9 .. -0.0) |
| music +20 dB | 4.1 | 4.2 | 4.1 | 4.1 | 5.6 | 7.7 | +0.0 (-0.3 .. +0.3) |
| background -5 dB | 29.3 | 31.4 | 27.7 | 31.2 | 35.4 | 40.0 | -1.6 (-5.4 .. +4.3) |
| background +0 dB | 15.8 | 17.9 | 12.7 | 13.8 | 16.6 | 22.8 | -3.0 (-8.4 .. +0.0) |
| background +5 dB | 8.1 | 8.6 | 7.8 | 8.0 | 9.2 | 10.8 | -0.4 (-0.8 .. +0.1) |
| background +10 dB | 5.6 | 6.5 | 5.6 | 5.8 | 6.9 | 8.2 | -0.0 (-0.4 .. +0.4) |
| background +20 dB | 4.1 | 4.2 | 4.0 | 4.2 | 5.6 | 7.7 | -0.0 (-0.3 .. +0.3) |

Noise alone (no speech): share of results taken for a question (%)

| condition | raw | chosen |
|---|---|---|
| music alone | 1.0 | 0.7 |
| background alone | 5.7 | 4.0 |

Recognition time (chosen): mean 0.30 s, p95 up to 0.53 s, for 6.1 s of audio on average.
