# Sound Spy: choosing what to hear, and a voice assistant that hears through noise

*Material for the project report. The text is meant to be copied into the faculty's template and
shortened where needed. Every number comes from [evaluation.md](evaluation.md), where each table names
its date, its data and the command that repeats it.*

| | |
|---|---|
| University | Technical University of Cluj-Napoca |
| Faculty, programme | Faculty of Technologies and Systems of Telecommunications, year 3 |
| Course | Architecture of Microprocessors |
| Author | Sichet Andrei-Doru |

## Abstract

Sound Spy is a program for an ordinary laptop that lets its user choose what to hear. In the first
mode, *Sound Focus*, a neural network recognises seven types of sound four times a second. The types the
user selects are kept, and everything else is turned down, live in the headphones. In the second mode, the
*Assistant*, the same speech enhancement cleans a spoken question, which is then recognised, answered by a
language model and spoken aloud. All models run on the laptop, on a graphics card with 4 GB of memory; only a
web search uses the internet.

In a real room, music in the pauses of speech becomes 33 to 42 dB quieter while 0.3 % of the
speech frames are cut. The whole path from microphone to loudspeaker takes 222 ms, of which 150 ms belong to the sound
devices. An experiment with 1,480 recordings joins the two modes: with speech 5 dB weaker than the noise, the
enhancement lowers the word error rate from 28.6 % to 21.7 % and raises the share of correct answers from 67 % to
76 %. With speech at least as loud as the noise, its effect on the answers is too small to be shown, and nowhere does
it do measurable harm.

## 1. Introduction and objectives

### 1.1 The problem

A microphone records everything at once. In a cafeteria, a conversation, the music from a loudspeaker and the
clatter of plates arrive as a single signal. People can direct their attention to one of these sounds;
programs usually cannot. Noise-cancelling headphones remove *all* sound, and the noise suppression of
video calls keeps only speech. Neither lets the user decide.

The project asks two questions:

1. Can a laptop, with its built-in microphone and without any cloud service, let its user choose which *types* of
   sound to hear, live?
2. Is the result useful to another program? The test case is a voice assistant that has to understand a
   question over music or background noise.

### 1.2 Objectives

| objective | reached? | where |
|---|---|---|
| recognise several sound types live | yes: 7 types, 4 times a second | 5.1 |
| keep the chosen types and attenuate the rest, live, with a delay that is usable with headphones | yes: 193 to 222 ms in total, measured | 5.2 to 5.4 |
| measure the result objectively, also in a real room | yes: held-out recordings of the owner | 5.3 |
| an assistant that runs on the laptop, answers questions about the laptop and the world, and names its sources | yes | 5.5 to 5.8 |
| show whether the first part helps the second | yes: in strong noise | 5.9 |
| a program that another person can install and use | yes: one command to start, a health check, a manual | 3.4 |

### 1.3 The change of direction

The original plan had two more modes: choosing sounds by *direction*, and following one moving source. Both need a
microphone array, several microphones at known positions whose tiny differences in arrival time tell where a
sound comes from. No affordable array was available (the one considered was a ReSpeaker with four microphones),
and the two microphones of a laptop are too close together to replace it.

On 15 December 2026 the two spatial modes were therefore replaced by the voice assistant. This was more than
a substitute: the assistant *uses* the speech enhancement that already existed, and its benefit can be
measured in words and answers instead of decibels. The architecture survived the change almost
untouched, because the signal chain is built from exchangeable stages (chapter 3).

### 1.4 Method of work

The project was built in 14 steps (00 to 13) from 13 November to 18 December 2026. Each step had a written
specification with acceptance criteria, tests, and a report with measurements, also where a target was missed. The
code was written with the help of an AI programming assistant (Claude Code), from the owner's specifications; the
owner tested every step live, made the recordings, scored the language models blind and took the decisions.

## 2. Background and related work

**Choosing sounds by type.** *Target sound extraction* separates one named sound from a mixture. Veluri et al.
introduced Waveformer [2], the first network that does this in real time, and put it into binaural
headphones in *Semantic Hearing* [1]. Both are the model for this project: Sound Spy uses the Waveformer network
and their way of rendering training mixtures from sound libraries, but works with one laptop microphone
instead of two microphones at the ears.

**Enhancing speech.** Extracting speech is an easier and much better studied problem than extracting an arbitrary
sound. DeepFilterNet [3, 4] works in two stages: it corrects the coarse spectral envelope in 32 bands spaced
like human hearing, then restores the periodic part of the voice with short complex filters. It runs in
real time on a processor.

**Recognising sounds.** AudioSet [8] is an ontology of sound events with two million labelled clips. Networks
trained on it, such as PANNs [6] and the much smaller EfficientAT [5], which is based on MobileNetV3 [7], can be
adapted to a new set of classes with little data.

**Recognising speech.** Whisper [14] is a transformer trained on 680,000 hours of speech from the internet. It is robust
against noise to begin with, so enhancement in front of it does not automatically help. Iwamoto et al. [15]
show that the *artefacts* an enhancer adds harm recognition more than the noise it leaves; Sato et al. [16]
therefore switch between the enhanced and the original signal. The experiments in 5.5 and 5.9 confirm this for a
small, local system.

**Language models with sources.** A language model small enough for a laptop knows less than a large one and
does not notice when it is wrong. *Retrieval-augmented generation* [18] gives the model passages to read before it
answers. This makes facts checkable, but opens a new risk: web pages are written by strangers and may contain
instructions aimed at the model, so-called indirect prompt injection [20].

**Measuring.** Extraction is measured with the scale-invariant signal-to-distortion ratio, SI-SDR [12]. For a clean
reference $s$ and an estimate $\hat{s}$:

$$\text{SI-SDR} = 10 \log_{10} \frac{\lVert \alpha s \rVert^2}{\lVert \alpha s - \hat{s} \rVert^2}, \qquad \alpha = \frac{\hat{s}^{T} s}{\lVert s \rVert^2}$$

The factor $\alpha$ makes the result independent of the volume. *SI-SDRi* is the improvement over the unprocessed
mixture. Speech recognition is measured with the word error rate: wrong, missing and additional words, divided by the
number of words that were said. Detection is measured with the mean average precision (mAP), the area under
the precision-recall curve, averaged over the classes.

## 3. System architecture

### 3.1 Overview

![The whole system](figures/architecture.png)

Sound Spy consists of two programs on the same laptop. The **backend** (Python 3.11, FastAPI) owns the
sound devices and all models. The **frontend** (React, TypeScript) is a web page that controls it. The browser never
touches the microphone: browsers apply their own echo cancellation and noise suppression, which would falsify every
measurement. Commands travel over HTTP, live values and answers over a WebSocket.

The language model runs in a third program, Ollama, which is reached only through its local HTTP interface.

| part | size |
|---|---|
| backend | about 42,100 lines of Python in 205 files (and 18,500 lines of tests in 88 files) |
| frontend | about 6,000 lines of TypeScript and CSS in 63 files (and 2,900 lines of tests) |
| automatic tests | 1,294 for the backend (about 5 minutes), 132 for the frontend; none needs a microphone, a graphics card, a network or a downloaded model |

The page has one tab per mode. In *Sound Focus* the user picks the sound types to keep; the page shows what is
recognised, the input and output spectrograms and the levels. In the *Assistant* the conversation shows every
answer with the steps taken and its numbered sources.

![Sound Focus playing a recording of talking over music, Speech kept: the output spectrogram (lower) is dark where only music plays](figures/app_sound_focus.png)

![The Assistant after a question about this computer and one answered from the web, with its sources](figures/app_assistant.png)

### 3.2 The chain of Sound Focus

![The chain of Sound Focus](figures/chain_sound_focus.png)

The sound arrives in pieces (*chunks*) of 20 ms. Every stage is a small object that takes a chunk and returns a
chunk and keeps what it needs to remember between them. The same stages process a live session and a saved
file, so what is evaluated offline is the program that runs live.

Stages that only observe (level meters, the detector) sit beside the chain and cannot delay it. The detector in
particular runs on its own thread: when it is late, the sound goes on.

### 3.3 The pipeline of the Assistant

![The pipeline of the Assistant](figures/pipeline_assistant.png)

While the button is held, the enhanced voice is collected, with 300 ms before and after the press. Recognition,
language model and voice each have their own thread. They overlap: the voice speaks the first sentence while the
language model still writes the third one.

### 3.4 Constraints that shaped the design

- **4 GB of graphics memory.** The language model needs about 3 GB. Therefore only one mode's models are in memory
  at a time, the voice is computed on the processor, and the language model is loaded last and freed first.
- **The sound must not wait.** An audio thread that misses its 20 ms is heard as a click. It runs with Windows'
  scheduling class for audio (MMCSS) on the fast cores; Python's garbage collection is frozen during a session.
- **Nothing leaves the laptop** except the words of a web search, and those are filtered (4.7).
- **Anybody should be able to start it.** One command (`start.ps1`) checks the installation, starts the
  backend and opens the page. A *System check* tells what is missing and gives the exact command that fixes it.

## 4. Methods

### 4.1 Data

Training material was rendered from public collections: FSD50K [9] (51,197 clips) and ESC-50 [10] (2,000 clips),
later also LibriSpeech [11]. The clips were mapped to seven classes through the AudioSet ontology: speech, music,
footsteps, dishes and cutlery, chair scraping, alarms, traffic.

- **Roles.** A clip is *foreground* if it contains exactly one of the seven classes, *background* if it contains none,
  and otherwise is not used: it would teach the network that music belongs to speech.
- **Splits without leaks.** FSD50K's proposed split puts 926 uploaders on both sides; one person's recordings
  resemble each other. Every uploader was moved to one side.
- **Activity maps.** Most clips are partly silent. For each clip the active parts were measured, so that an
  event really begins where the recipe says.
- **Recipes instead of files.** 20,000 training, 2,000 validation and 2,000 test mixtures of 6 s are stored as recipes (clips,
  positions, levels). They can be rendered identically at any time, and the clean target is known exactly.

### 4.2 Detection

EfficientAT mn10_as (4.9 million parameters, trained on AudioSet) got a new output layer for the seven classes and was
fine-tuned for 3.7 hours on the laptop. It hears windows of 1 s, four times a second. The output is
smoothed with a fast attack and a slow release, and a class counts as present above its own threshold, which was
chosen on the validation set.

### 4.3 Extraction: three methods

**Baseline (classical).** A time-varying Wiener filter. The detector says *when* the selected sound is there; in the other moments
the spectrum of the background is learned, and the filter

$$G(k, n) = \max\left(\frac{\hat{P}_s(k,n)}{\hat{P}_s(k,n) + \hat{P}_b(k,n)},\; G_{min}\right)$$

attenuates each frequency $k$ by its estimated share of background. It is transparent and cheap, but comes as late as
the detector, and it cannot separate sounds that overlap in frequency.

**Neural.** Waveformer (3.9 million parameters) with a label vector for the selected classes, fine-tuned in 5.4 hours on the
project's mixtures, half of them in simulated rooms. The loss combines SNR and SI-SNR, and punishes output where
the selected sound is absent. It works in steps of 9.4 ms at 44.1 kHz inside a 48 kHz session, through a streaming
resampler. Its delay is 10.6 ms.

**Hybrid (the default).** No single network was best at everything, so the selection decides the route:

- *Speech alone* goes through DeepFilterNet3, unchanged as published, converted to ONNX and run on the
  processor. It needs 40 ms of look-ahead.
- *Every other selection* goes through the Waveformer.

**Gates.** Both networks leave a quiet remainder of the unwanted sound, which is most noticeable when the wanted one pauses. A gate
closes the output in the pauses. On the speech route it follows the enhancer itself: for a voice, the output is about 5 dB
below the input; for music, 30 to 45 dB. The ratio between them tells whether somebody is speaking, without
waiting for the detector. On the Waveformer's route the detector closes the gate, and the network's
output reopens it at once.

### 4.4 Input gain: a lesson from the real room

In the first real recording the enhancer removed the first seconds of speech. The laptop's microphone is
quiet (peaks around −29 dBFS), and the network's internal level estimate needed seconds to adapt. A gain of +10 dB in front of
the network, taken back behind it, reduced the share of cut speech from 12.1 % to 0.2 %. No synthetic test
had shown the problem.

### 4.5 Speech recognition

Whisper `small.en` runs through faster-whisper with 8-bit weights on the graphics card (about 300 MB). The enhancement in front of it
is *weaker* than in Sound Focus: 10 dB and no gate (5.5). Results that look like noise are rejected by the
recogniser's own confidence values. Names that Whisper cannot know (*Cluj*, *Qwen*) are handled by a second
look: only if the first text contains something that sounds like a listed name, the recording is decoded again
with the list.

### 4.6 Language model and routing

Six models that fit on the card were compared (5.6); **Qwen3.5 4B** [22], quantised to 4 bits, was chosen by a blind
review. It remembers up to 8,192 tokens of conversation; older questions are dropped first.

Before the model is asked, a **router** decides whether a question needs this computer's data, the web, or
nothing. Rules recognise the clear cases ("How much RAM…", "latest version of…"). The model decides the rest by
calling a tool. The user can overrule both with a switch.

### 4.7 Tools

**This computer.** Eleven categories (graphics card, memory, drives, battery, software …) are read, never written. Addresses,
serial numbers and user names are left out at the source, so that they cannot reach an answer.

**The web.** The model writes the search words; a filter removes personal data, values read on this computer, and
figures the user never mentioned. Three pages are read in parallel, and the passages that fit best are chosen with
BM25 [19] (at most 1,500 tokens) and numbered. Then three checks follow that do not trust the model:

1. If the pages contain less than half of what the question names, the program says "The pages I found don't
   answer this."
2. A figure in the answer that is on none of the pages is replaced by "(the sources don't state this)".
3. An answer without a source number gets one, or is marked.

**Protection against instructions in pages.** After a page was read, no tool can run for that answer, whatever
the model asks for. A hostile page can therefore change the words of one answer, but it cannot cause an action or
send data anywhere. This is a property of the program, not a request to the model.

### 4.8 Voice and transcript

Kokoro-82M [23] computes the voice on the processor. Text is first turned into words that can be spoken ("8 GB" into
"8 gigabytes"), then cut into sentences, and each sentence is spoken as soon as it is complete. Pressing the button
silences the voice within about 150 ms; what the microphone still heard of it is cut out of the new question
(*echo guard*). A conversation can be saved as Markdown or PDF with its sources.

## 5. Experiments and results

All measurements were made on one laptop: Intel Core i5-12450H, 16 GB RAM, NVIDIA RTX 3050 Ti with 4 GB, built-in microphone,
Windows 11. Decisions were made on validation or tuning data; the numbers below come from test data that was
not used for decisions, unless the table says otherwise.

### 5.1 Detection

![Detection, average precision per class](figures/detection_ap.png)

| | published model | fine-tuned |
|---|---|---|
| mAP, test mixtures | 0.409 | **0.559** |
| best class (speech) | 0.664 | 0.732 |
| most improved (alarms) | 0.434 | 0.662 |
| hardest (traffic) | 0.229 | 0.415 |

Fine-tuning improves every class. The mixtures are hard on purpose: up to six overlapping sounds in windows
of one second.

### 5.2 Extraction on synthetic mixtures

500 test mixtures, attenuation 30 dB:

| system | SI-SDRi, mean | output when the chosen sound is absent |
|---|---|---|
| Baseline, live | −4.85 dB | −28.7 dB |
| Baseline, whole file known in advance | +2.19 dB | −26.6 dB |
| Neural (Waveformer) | **+3.28 dB** | −12.5 dB |
| Hybrid, live | +2.04 dB | −21.3 dB |
| Hybrid, whole file known in advance | +3.02 dB | −22.9 dB |
| *limit of a perfect detector with the Baseline* | *+8.09 dB* | *−30.0 dB* |

![SI-SDR improvement of every system](figures/extraction_si_sdri.png)

Two results matter here. First, the live baseline makes the signal *worse*: its detector knows about a sound only after
it has begun. Second, the Hybrid is not the best in the mean. It gives up 1.2 dB on mixtures for 9 dB more
silence when the chosen sound is absent, and for speech it is clearly better: read speech with one other
sound improves by 11.9 dB live, against 8.1 dB for the Waveformer.

### 5.3 Real room

Speech, music and room tone were recorded separately with the laptop microphone and mixed digitally. The correct output is
therefore known exactly, although the recordings are real. One session was used for tuning, another one,
recorded later, was scored once.

| held-out session, live | speech at −5 / 0 / +5 / +10 dB against the music (SI-SDRi) | music alone | speech cut |
|---|---|---|---|
| Baseline | −4.8 / −1.9 / −2.7 / −5.0 dB | −40.0 dB | 30.7 % |
| Neural | +3.7 / +3.3 / +2.5 / +1.2 dB | −22.5 dB | 5.6 % |
| **Hybrid** | **+10.5 / +9.9 / +8.2 / +6.3 dB** | **−46.4 dB** | **0.3 %** |

![Music in the pauses of speech](figures/pause_suppression.png)

In the pauses, classical music becomes 33 dB (short pauses) to 42.5 dB (long pauses) quieter. A song with vocals stays at
−15 dB: its singer *is* a voice, and the system has no reason to remove it.

### 5.4 Real time

![Where the delay comes from](figures/latency_breakdown.png)

| path from microphone to loudspeaker, measured with clicks | delay |
|---|---|
| sound devices alone | 150 ms |
| Sound Spy without processing | 193 ms |
| Waveformer route | 203 ms |
| speech route | 222 ms |

The operating system reports only 44 ms for the sound devices; the acoustic measurement found 150 ms. Without
measuring, the report would have claimed 124 ms. In long runs of 30 and 10 minutes the processing needed at
most 37 % (speech) and 61 % (other types) of the available time, and the sound was never interrupted.

### 5.5 Speech recognition

LibriSpeech test-clean, 300 sentences with music and background sounds at five ratios:

| | clean | all noisy conditions |
|---|---|---|
| microphone as it is | 3.8 % | 10.9 % |
| **enhanced, 10 dB, no gate** (used) | 3.6 % | **9.7 %** |
| enhanced, 10 dB, gate | 3.7 % | 10.4 % |
| enhanced, 20 dB, gate | 3.9 % | 13.1 % |
| enhanced, 30 dB, gate (as Sound Focus) | 4.3 % | 14.8 % |

![Word error rate in noise](figures/asr_noise.png)

What sounds best to a person is worst for the recogniser. The settings of Sound Focus would have made the
assistant understand *less* than the plain microphone. In the owner's room, all 20 held-out questions were
recognised without an error, also with music playing.

### 5.6 Choice of the language model

65 questions, three times each, scored automatically; then 15 answers per model scored from 1 to 5 by the owner without knowing
which model wrote them:

| model | automatic score | owner, blind | first word | graphics memory |
|---|---|---|---|---|
| **Qwen3.5 4B** | 95 % | **4.47** | 0.23 s | 3.4 GB |
| Granite 4.1 3B | 95 % | 4.27 | 0.05 s | 3.0 GB |
| Gemma 4 E2B | 93 % | 4.27 | 0.09 s | 2.1 GB |
| Qwen3.5 2B | 92 % | 3.53 | 0.12 s | 2.0 GB |

The automatic scores cannot separate the best models; the blind review could.

### 5.7 Tools

| | model alone | rules and model |
|---|---|---|
| right tool, 40 test questions, 3 times each | 96 % | **100 %** |
| right tool, 55 questions written by another language model | 96 % | 98 % |

All answers about the laptop contained the value read at that moment, and none contained private data. Of 20 web questions, **95 %** were answered
correctly with a cited page that says so, including three questions about things that do not exist. The
references were checked by the owner. One evening later, two of three new questions failed (5.9), so
20 questions describe the method, not every topic.

### 5.8 Voice and response times

Kokoro needs 0.36 s of computing (0.52 for the slowest of 16 new sentences) for each second of speech. The alternative, Piper, needs only 0.04 to 0.22 s; Kokoro
was chosen by listening.

During the hour-long run of 18 December (40 spoken questions, the voice switched on), measured from the moment the
button was released:

| step | median (95th percentile) |
|---|---|
| the recognised question appears | 0.73 s (95 %: 0.89) |
| the first word of the answer is written | 0.98 s (95 %: 1.40) |
| the answer is complete | 1.71 s (95 %: 2.54) |
| the first word is heard | 2.01 s (95 %: 2.59) |

The recognition itself takes 0.43 s, and the model writes 52 tokens per second.
Answers about the laptop were complete within 2 s; web answers took 3 to 6 s with stored pages and about 7 s with new searches
(median), most of it for the search service and reading the pages.

### 5.9 Does Sound Focus help the assistant?

This experiment joins both halves of the project. The owner's 40 recorded questions were mixed with music, with people
talking, and with music recorded in the owner's room, at four ratios and with three different noises each:
1,480 recordings in all. Each went through the complete chain twice, without and with the enhancement: recognition, router,
tools, language model. An answer was judged automatically where this is possible (27 of the 40 questions).
Nothing was tuned on the results.

![Word errors and correct answers in noise](figures/e2e_noise.png)

| speech against noise | word errors: raw → enhanced | right tool | right answer | change in right answers (95 % interval) |
|---|---|---|---|---|
| no noise | 0.4 → 0.4 % | 100 → 100 % | 100 → 100 % | 0 |
| +10 dB | 0.9 → 0.7 % | 100 → 100 % | 98 → 98 % | +0.4 (0.0 to +1.2) |
| +5 dB | 2.6 → 1.8 % | 99 → 100 % | 95 → 96 % | +0.8 (−1.2 to +2.9) |
| 0 dB | 8.6 → 6.9 % | 95 → 97 % | 89 → 91 % | +1.6 (−1.2 to +4.5) |
| **−5 dB** | **28.6 → 21.7 %** | **86 → 89 %** | **67 → 76 %** | **+9.1 (+3.7 to +14.4)** |

In plain words:

- **It helps when the noise is louder than the voice.** At −5 dB, one wrong answer in four becomes a right one. The effect is largest
  for the music recorded in the real room (59 to 75 % right answers).
- **It makes no provable difference when the voice is at least as loud as the noise.** The recogniser copes by itself, and there is little left to win.
- **It does not help reliably against other people talking.** The enhancer keeps voices, all of them. At −5 dB
  more questions took the right way, but neither word errors nor right answers changed by more than chance.
- **Nowhere does it do measurable harm**, and a stronger setting (20 dB) is not better than 10 dB.

The small experiment with real web searches at 0 dB (three questions) showed another limit: one question was heard correctly every time
and still answered wrongly, because the pages found that evening were poor. Beyond a certain point,
the microphone is not what limits the assistant.

### 5.10 Robustness

Every failure that a live demonstration can meet was caused on purpose, with the real application. Hardware and network
failures were simulated (a device that stops delivering sound, a relay in front of Ollama that is switched off, a name service
that fails), because a simulation can be repeated after every change and the owner's own Ollama had to stay untouched.

| case | result |
|---|---|
| Ollama stopped before the assistant starts | pass |
| Ollama stopped during an answer | pass |
| Internet off | fixed |
| Search limit reached | pass |
| Microphone or headphones unplugged, Sound Focus and Assistant | fixed |
| 60 minutes alternating every 5 minutes | fixed |
| 30 quick mode changes | fixed |
| 100 typed questions in one conversation | fixed |
| Low disk space on C: or D: | pass |
| The one underrun of step 09; pauses between spoken sentences | known limitation |

*Fixed* means that the test found a fault that was then repaired; the details are in section 13 of `evaluation.md`. Most fixes
made a message clearer. Three were real faults: thirty quick changes of mode queued thirty complete loads of the models (now an
outdated load is given up); Ollama kept every processed prompt in the computer's memory, up to 8 GB (the health check now asks for
the setting that switches this off, and the app reloads the model above 4 GB); and that new guard also counted Ollama's own updater,
which held a 4.4 GB download in memory during the hour-long run, and reloaded the model twice for nothing.

In the hour of alternating use, Sound Focus had **0 underruns** in 6 periods of 5 minutes, and the memory
did not grow: Sound Spy 1341 → 437 MB (Windows took memory back while the computer was nearly full), graphics card 286 → 294 MB in Sound Focus,
3559 → 3559 MB in the assistant. Sound Focus started in 5.4 s after the assistant, the assistant in
10.5 s after Sound Focus (median), because each mode frees the other's models.

## 6. Negative results and lessons

| what was tried | what happened | what was learned |
|---|---|---|
| **A second training with a penalty for leakage** (9.5 hours, two runs) | less leakage, but 0.4 to 0.8 dB less quality; most targets missed; the first network stayed | a loss that forces silence also removes quiet parts of the wanted sound |
| **An output gate for the Waveformer** | it cannot recognise the network's *confident* mistakes: music taken for speech holds it open | a gate needs an independent witness. On the speech route, where the enhancer separates voice and music by 20 dB, the same idea works |
| **Two networks in a row** | worse than the speech enhancer alone in all tests but silence | each network adds its own errors |
| **Sound Focus's settings for recognition** | more word errors than without any processing | "sounds better" and "is understood better" are different goals; measure the goal |
| **Giving the recogniser a list of names every time** | it recited the list in 156 of 160 recordings of plain noise | a prompt biases a model also when nothing is there; now it is used only for a second look |
| **DuckDuckGo as a search service** | answers programs with a test for humans | it was dropped, not tricked; an official interface exists elsewhere |
| **A half-precision voice** | 30 of 270 sentences were silent | a benchmark with one sentence had shown nothing |
| **A shorter sound buffer and exclusive access to the device** | 10 ms less delay in one case, but up to 43 interruptions in 3 minutes | a short delay is worthless if the sound breaks |

General lessons: real recordings revealed what synthetic mixtures did not (4.4); measured delay was
100 ms longer than reported delay (5.4); and most errors of the final assistant come from the sources and the
small language model, not from the sound.

## 7. Limitations and future work

**Limitations.** Every voice counts as speech, also a singer or a neighbour. The system is adapted to one
microphone. Chair scraping is hardly extracted at all (−2.2 dB live). The language model can be wrong, and only figures in
web answers are checked against the pages, not names. A question that was misheard is sometimes answered with a confident invention.
The assistant understands English only. The free web search has a daily limit. The recordings of the real-room
tests come from one speaker and one room.

**Future work.**

- **A microphone array** would bring back the two spatial modes and make it possible to separate several
  talkers by direction: the natural answer to the largest limitation. The engine already carries several channels.
- **Enrolment of a voice**: extracting one known speaker, with the same single microphone.
- **Larger language models**: with 8 GB of graphics memory, models with 8 to 12 billion parameters and both
  modes at the same time become possible.
- **Checking names as well as figures** against the pages read.
- **Headphones with less delay**, over a wired interface: 150 of the 222 ms are outside the program.

## 8. Conclusion

Sound Spy shows that an ordinary laptop can let its user choose what to hear, live, without a cloud service. The
classical approach, a filter steered by a detector, was too late to be useful. A combination of two published networks,
each used for what it does best, and two gates reaches 10 dB of separation in a real room and almost silent pauses.

The second half gave the first one a purpose that can be measured. The enhancement makes the
assistant answer better when the surroundings are louder than the voice, and it changes nothing when they are not. That is a
smaller benefit than hoped for at the beginning, and a more reliable one: it was measured over the whole chain, from
the sound to the answer.

This was a very interesting project to work on, and besides the technical aspects I also learned to research
better, from open-source projects and from research papers.

## 9. References

The numbers are those of [literature.md](literature.md), which also says what was taken from each work.

1. B. Veluri, M. Itani, J. Chan, T. Yoshioka, S. Gollakota. "Semantic Hearing: Programming Acoustic
   Scenes with Binaural Hearables". *Proc. 36th ACM Symposium on User Interface Software and
   Technology (UIST)*, 2023, pp. 1–15. doi:10.1145/3586183.3606779. Code (MIT):
   https://github.com/vb000/SemanticHearing
2. B. Veluri, J. Chan, M. Itani, T. Chen, T. Yoshioka, S. Gollakota. "Real-Time Target Sound
   Extraction". *Proc. IEEE ICASSP*, 2023, pp. 1–5. doi:10.1109/ICASSP49357.2023.10094573. Code (MIT):
   https://github.com/vb000/Waveformer
3. H. Schröter, A. N. Escalante-B., T. Rosenkranz, A. Maier. "DeepFilterNet: A Low Complexity Speech
   Enhancement Framework for Full-Band Audio Based on Deep Filtering". *Proc. IEEE ICASSP*, 2022,
   pp. 7407–7411. doi:10.1109/ICASSP43922.2022.9747055
4. H. Schröter, A. N. Escalante-B., T. Rosenkranz, A. Maier. "DeepFilterNet: Perceptually Motivated
   Real-Time Speech Enhancement". *Proc. Interspeech*, 2023, pp. 2008–2009. arXiv:2305.08227. Code (MIT
   or Apache-2.0): https://github.com/Rikorose/DeepFilterNet
5. F. Schmid, K. Koutini, G. Widmer. "Efficient Large-Scale Audio Tagging via Transformer-to-CNN
   Knowledge Distillation". *Proc. IEEE ICASSP*, 2023, pp. 1–5. doi:10.1109/ICASSP49357.2023.10096110.
   Code (MIT): https://github.com/fschmid56/EfficientAT
6. Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang, M. D. Plumbley. "PANNs: Large-Scale Pretrained Audio
   Neural Networks for Audio Pattern Recognition". *IEEE/ACM Transactions on Audio, Speech, and Language
   Processing*, vol. 28, 2020, pp. 2880–2894. doi:10.1109/TASLP.2020.3030497
7. A. Howard et al. "Searching for MobileNetV3". *Proc. IEEE/CVF ICCV*, 2019, pp. 1314–1324.
8. J. F. Gemmeke, D. P. W. Ellis, D. Freedman, A. Jansen, W. Lawrence, R. C. Moore, M. Plakal,
   M. Ritter. "Audio Set: An Ontology and Human-Labeled Dataset for Audio Events". *Proc. IEEE ICASSP*,
   2017, pp. 776–780. doi:10.1109/ICASSP.2017.7952261
9. E. Fonseca, X. Favory, J. Pons, F. Font, X. Serra. "FSD50K: An Open Dataset of Human-Labeled Sound
   Events". *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 30, 2022,
   pp. 829–852. doi:10.1109/TASLP.2021.3133208
10. K. J. Piczak. "ESC: Dataset for Environmental Sound Classification". *Proc. 23rd ACM International
    Conference on Multimedia*, 2015, pp. 1015–1018. doi:10.1145/2733373.2806390
11. V. Panayotov, G. Chen, D. Povey, S. Khudanpur. "Librispeech: An ASR Corpus Based on Public Domain
    Audio Books". *Proc. IEEE ICASSP*, 2015, pp. 5206–5210. doi:10.1109/ICASSP.2015.7178964
12. J. Le Roux, S. Wisdom, H. Erdogan, J. R. Hershey. "SDR – Half-Baked or Well Done?". *Proc. IEEE
    ICASSP*, 2019, pp. 626–630. doi:10.1109/ICASSP.2019.8683855
13. P. C. Loizou. *Speech Enhancement: Theory and Practice*, 2nd ed. CRC Press, 2013.
14. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. "Robust Speech Recognition via
    Large-Scale Weak Supervision". *Proc. ICML*, PMLR 202, 2023, pp. 28492–28518. arXiv:2212.04356
15. K. Iwamoto, T. Ochiai, M. Delcroix, R. Ikeshita, H. Sato, S. Araki, S. Katagiri. "How Bad Are
    Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR". *Proc. Interspeech*, 2022,
    pp. 5418–5422. doi:10.21437/Interspeech.2022-318
16. H. Sato, T. Ochiai, M. Delcroix, K. Kinoshita, T. Moriya, N. Kamo. "Should We Always Separate?:
    Switching Between Enhanced and Observed Signals for Overlapping Speech Recognition". *Proc.
    Interspeech*, 2021, pp. 1149–1153. doi:10.21437/Interspeech.2021-2253
17. M. Bisani, H. Ney. "Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation".
    *Proc. IEEE ICASSP*, 2004, vol. 1, pp. 409–412. doi:10.1109/ICASSP.2004.1326009
18. P. Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks". *Advances in
    Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 9459–9474. arXiv:2005.11401
19. S. Robertson, H. Zaragoza. "The Probabilistic Relevance Framework: BM25 and Beyond". *Foundations and
    Trends in Information Retrieval*, vol. 3, no. 4, 2009, pp. 333–389. doi:10.1561/1500000019
20. K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, M. Fritz. "Not What You've Signed Up For:
    Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection". *Proc. 16th ACM
    Workshop on Artificial Intelligence and Security (AISec)*, 2023, pp. 79–90.
    doi:10.1145/3605764.3623985
21. A. Barbaresi. "Trafilatura: A Web Scraping Library and Command-Line Tool for Text Discovery and
    Extraction". *Proc. ACL-IJCNLP: System Demonstrations*, 2021, pp. 122–131.
    doi:10.18653/v1/2021.acl-demo.15
22. Qwen Team. "Qwen3.5: Towards Native Multimodal Agents". February 2026.
    https://qwen.ai/blog?id=qwen3.5. Model card: https://huggingface.co/Qwen/Qwen3.5-4B
23. hexgrad. "Kokoro-82M". Model card, 2025. https://huggingface.co/hexgrad/Kokoro-82M
24. Y. A. Li, C. Han, V. S. Raghavan, G. Mischler, N. Mesgarani. "StyleTTS 2: Towards Human-Level
    Text-to-Speech through Style Diffusion and Adversarial Training with Large Speech Language Models".
    *NeurIPS*, vol. 36, 2023. arXiv:2306.07691

Programs: faster-whisper (https://github.com/SYSTRAN/faster-whisper), CTranslate2
(https://github.com/OpenNMT/CTranslate2), Ollama (https://ollama.com), llama.cpp
(https://github.com/ggml-org/llama.cpp), ONNX Runtime (https://onnxruntime.ai), PyTorch
(https://pytorch.org). The licences of every package and model are in
[project_insights.md](../project_insights.md), chapter 33, and on the *About* panel of the app.

## Appendix: what else to take into the report

| for | take |
|---|---|
| more tables, per class and per condition | [evaluation.md](evaluation.md) |
| how any part works, in plain language | [project_insights.md](../project_insights.md) |
| reasons for decisions, with dates | [decisions.md](decisions.md) |
| screenshots (taken with the app running, 18 Dec; the System check too) | `docs/figures/app_*.png` |
| the demonstration | [demo.md](demo.md) |
| licences of all packages, models and data | [project_insights.md](../project_insights.md), chapter 33 |

- **Abstract:** in English only.
- **Source code:** linked, not attached: https://github.com/AndreiSichet/Sound_Spy
