# Choices on dev-clean (100 utterances)

WER in %. Noisy = mean over the conditions with noise; enhanced = enhanced 10 dB.

| model | noisy, enhanced | noisy, raw | clean, enhanced | clean, raw | 5 s on the GPU (s) | on the CPU (s) | VRAM (MB) |
|---|---|---|---|---|---|---|---|
| base.en | 12.8 | 14.7 | 5.2 | 5.0 | 0.12 | 0.59 | 218 |
| small.en **(chosen)** | 6.5 | 7.2 | 3.3 | 3.5 | 0.23 | 1.64 | 296 |
| distil-small.en | 8.0 | 9.1 | 3.7 | 4.0 | 0.16 | 1.58 | 232 |
| distil-medium.en | 8.4 | 9.1 | 4.4 | 4.6 | 0.25 | 4.06 | 456 |

| enhancement | noisy | clean |
|---|---|---|
| raw | 7.2 | 3.5 |
| enhanced 3 dB | 6.7 | 3.6 |
| enhanced 6 dB | 6.6 | 3.3 |
| enhanced 10 dB **(chosen)** | 6.5 | 3.3 |
| enhanced 20 dB | 7.8 | 3.4 |
| enhanced 3 dB + gate | 6.8 | 3.4 |
| enhanced 6 dB + gate | 6.9 | 3.5 |
| enhanced 10 dB + gate | 7.1 | 3.3 |
| enhanced 20 dB + gate | 9.0 | 3.6 |

| variant | noisy | clean | mean time (s) | noise alone taken for speech (%) |
|---|---|---|---|---|
| default | 6.5 | 3.3 | 0.25 | music 3.0, background 20.0 |
| vad | 7.0 | 3.7 | 0.26 | music 0.0, background 3.0 |
| beam_1 | 7.8 | 3.3 | 0.21 | music 4.0, background 13.0 |

Chosen: small.en, enhanced 10 dB, VAD off, beam 5.
