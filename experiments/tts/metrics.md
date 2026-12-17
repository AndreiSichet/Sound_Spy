# The voice: Kokoro and Piper compared

Processor only (i5-12450H, plugged in). Sixteen sentences, each said once, because a real answer is always new;
speech is counted without the silence around it. Hiss: the quietest tenth of the recording against the voice's level.

| voice | computing per second of speech | worst sentence | hiss in the pauses |
|---|---|---|---|
| Kokoro-82M (full precision, 4 threads) | 0.40 s | 0.57 s | -61 to -44 dB |
| Piper en_GB-cori-high | 0.22 s | 0.24 s | -39 dB |
| Piper en_US-kristin-medium | 0.04 s | 0.08 s | -42 dB |
| Piper en_US-ljspeech-high | 0.22 s | 0.24 s | -35 dB |
| Piper en_US-norman-medium | 0.04 s | 0.05 s | -43 dB |

Licences: Kokoro-82M, its voices and misaki Apache-2.0. Piper (`piper-tts`) GPL-3.0-or-later; the four voices above are public domain,
other Piper voices are CC BY-NC-SA (ryan) or for research only (lessac).

Listening samples: `outputs/tts_samples/index.html` (on the laptop, not in Git).
