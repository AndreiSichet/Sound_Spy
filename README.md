# Sound Spy

**Choose what you hear, and ask a voice assistant that hears you through the noise.** Version 1.0.0

Sound Spy runs on an ordinary Windows laptop with an NVIDIA graphics card. It is a university project
(Telecommunications, Technical University of Cluj-Napoca).

| Tab | You... | The app... |
|---|---|---|
| **Sound Focus** | select one or more types of sound: speech, music, footsteps, dishes, chairs, alarms, traffic | recognises what is there, keeps the selected types and turns the rest down, live in your headphones |
| **Assistant** | hold a button (or Space) and ask | separates your voice from the room, writes the question down and answers it, with facts about the laptop or from the web (with sources) where needed; it can speak the answers and keep a transcript |

All models run on the laptop and no sound leaves it. Only a web search uses the internet: its search
words go to a search service, without personal data or figures read on the computer.

![Sound Focus: speech is kept while music plays](docs/figures/app_sound_focus.png)

![The Assistant: an answer with its sources](docs/figures/app_assistant.png)

**Does it work?** In a real room the music in the pauses of speech gets 33 to 42 dB quieter, with a measured
delay of 0.2 s. When the noise is louder than the voice, the enhancement raises the assistant's share of right answers
from 67 to 76 %; in quieter surroundings it makes no difference. All results:
[docs/evaluation.md](docs/evaluation.md).

| Document | For |
|---|---|
| [project_insights.md](project_insights.md) | how everything works, in plain language; chapter 2 is the **user manual** |
| [docs/evaluation.md](docs/evaluation.md) | all results, each with its date, data and command |
| [docs/report_material.md](docs/report_material.md) | the text of the project report |
| [docs/demo.md](docs/demo.md) | the script of the ten-minute demonstration |
| [docs/architecture.md](docs/architecture.md), [docs/decisions.md](docs/decisions.md), [docs/literature.md](docs/literature.md) | technical rules and interfaces; every decision with its reason; references |

## Quick start

Once it is installed (next section), in the project folder:

```powershell
.\start.ps1
```

It checks what Sound Spy needs, says what is missing, starts the backend, and opens the page at
**http://127.0.0.1:8765/**. The models load in the background (about 10 s). Stop it with **Ctrl+C** in
that window. If PowerShell refuses to run scripts: `powershell -ExecutionPolicy Bypass -File .\start.ps1`
(no admin rights needed).

**Sound Focus:** press **Start**, put on **headphones**, tick **Listen**, and click the sound types you want
to keep. **Space** switches *Bypass* (the unprocessed sound) on and off, **M** mutes.

**Assistant:** press **Start**, hold the round button or **Space**, ask in English, let go. Pressing again
interrupts the answer. Ask about the laptop ("How much space is left on drive D?") or about the world ("Who won the
Nobel Prize in Physics?"). **Auto / Search the web / Don't search** decides about the internet, **Speak
answers** reads them aloud, **Transcript mode** keeps the conversation as Markdown and PDF.

**System check** and **About** (top right) show whether everything is in place ([picture](docs/figures/app_system_check.png)), and which models and licences are in use.

## Requirements

| | |
|---|---|
| System | Windows 11, **Python 3.11** (other versions do not work), **Node.js 22** or newer, Git, [Ollama](https://ollama.com/download/windows) |
| Graphics card | NVIDIA with **4 GB**. Without one, Sound Focus runs with the *Baseline* method, and the Assistant is slow |
| Memory | 16 GB, of which about 4 GB are free when the Assistant starts |
| Drive C: | about 5.5 GB for the program (5.1 of them the Python packages), and 2.7 GB of downloads in pip's cache (`pip cache purge` empties it) |
| Drive D: | about 4.5 GB for the models (3.3 of them Ollama's). Training needs about 100 GB more. Another drive: `paths` in `backend/configs/default.yaml` |
| Microphone | the laptop's own, with Windows' *audio enhancements* switched **off** |
| Sound | headphones for Sound Focus: loudspeakers next to the microphone howl |

## First-time setup

All commands are for PowerShell. About 15 minutes and 3.5 GB of downloads, plus 3.3 GB for the language model.

**0. The code:**

```powershell
git clone https://github.com/AndreiSichet/Sound_Spy.git
cd Sound_Spy
```

**1. The backend.** PyTorch comes from its own address, so it is installed first.

```powershell
cd backend
py -3.11 -m venv .venv
.venv\Scripts\pip install "torch==2.11.0+cu126" "torchaudio==2.11.0+cu126" --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements-lock.txt
.venv\Scripts\pip install -e ".[api,data,ml,asr,tools,tts,dev]"
```

**2. The models that can be downloaded** (checked against their SHA-256, stored on D:):

```powershell
.venv\Scripts\soundspy data download deepfilternet   # speech enhancement, 25 MB
.venv\Scripts\soundspy data download whisper         # speech recognition, 470 MB
.venv\Scripts\soundspy data download tts             # the voice, 330 MB
```

**3. The two models trained in this project.** They are not in the repository (git ignores checkpoints). Copy
them from the computer they were trained on, or train them (see *Training* below):

```text
experiments\det_mn10_v1\checkpoints\best.pt          recognises the sound types, 20 MB
experiments\tse_waveformer_v1\checkpoints\best.pt    extracts the chosen sounds, 16 MB
```

Without them the app still starts: no sound types are recognised, Sound Focus works for *Speech* only, and the Assistant works
completely.

**4. The language model.** Install [Ollama](https://ollama.com/download/windows), then set two things for it: where it keeps
its models, and that it does not keep old questions in the computer's memory (otherwise up to 8 GB).

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_MODELS', 'D:\SoundSpyData\ollama\models', 'User')
[Environment]::SetEnvironmentVariable('LLAMA_ARG_CACHE_RAM', '0', 'User')
# quit Ollama (its icon next to the clock > Quit) and start it again from the Start menu, then:
.venv\Scripts\soundspy llm pull                      # 3.3 GB download
```

**5. The page:**

```powershell
cd ..\frontend
npm install
npm run build
cd ..
```

**6. Check it:**

```powershell
backend\.venv\Scripts\soundspy doctor               # every line OK? If not, it says what to type
.\start.ps1
```

## Development

```powershell
# backend (backend/, .venv\Scripts\activate)
soundspy serve            # API only, http://127.0.0.1:8765/docs (reload: --reload)
pytest                    # no microphone, GPU or datasets needed; slow tests: pytest -m slow
ruff check .

# frontend (frontend/, a second terminal)
npm run dev               # http://localhost:5173, proxies /api and /ws to the backend
npm run test; npm run lint; npm run typecheck; npm run build
```

Run the frontend checks from PowerShell (Git Bash confuses Vitest). The page in development
(`npm run dev`) and the built page (`soundspy app` / `start.ps1`) talk to the same backend.

## Commands reference

| Command | What it does |
|---|---|
| `soundspy doctor [--quick] [--offline] [--search]` | the health check: what is missing, and the command that fixes it |
| `soundspy app` | the whole app: API + the built page + model preloading, opens the browser (`start.ps1`) |
| `soundspy serve` | the API alone (development, with `npm run dev`) |
| `soundspy devices` · `check-mic [--meter]` | which microphone the profile uses; a 5 s level check |
| `soundspy record --seconds 10 --label x` | record into `data/raw` (WAV + JSON sidecar) |
| `soundspy measure-latency [--all]` | the real delay, measured acoustically (laptop speakers, headphones off, low volume) |
| `soundspy soak --minutes 30` | a long muted live session: underruns, RTF, delay, RAM, VRAM every minute |
| `soundspy soak --app [soak \| switches \| turns]` | the whole app under load: both modes in turn with spoken questions; quick mode changes; a conversation of 100 questions |
| `soundspy extract <wav> --labels speech [--method hybrid]` | process a recording offline into `outputs/processed` |
| `soundspy detect <wav>` | which sound types are in a recording, and when |
| `soundspy record-benchmark --pop` | record the real-room benchmark (speech, music, a song, room tone) |
| `soundspy evaluate detection \| extraction --method hybrid \| speech-gate \| hybrid-gate` | the evaluations (`--benchmark real --session A[+B]` for the real room) |
| `soundspy evaluate asr [--tune \| --benchmark real]` | word error rates of the assistant's speech recognition, with and without the enhancement |
| `soundspy record-asr-benchmark` | read 40 prompts aloud, in a quiet room and with music: the real-room test of the above |
| `soundspy llm status \| pull [--model X] \| ask "..."` | the assistant's language model in Ollama: state and what to do, installation, one question |
| `soundspy evaluate llm [--models X,Y]` | compare the language models of `configs/llm/default.yaml`; writes the blind review `outputs/eval/llm/review.md` |
| `soundspy evaluate llm --score-review` | merge the scores written into the blind review and choose |
| `soundspy evaluate asr --rescore` | count the stored transcripts again after a change of the counting rules |
| `soundspy evaluate tools [--part routing \| system \| search] [--fresh]` | the assistant's tools: does each question take the right way, are the answers about the laptop true, are the web answers right and supported by their sources |
| `soundspy evaluate e2e` | both halves together: the owner's questions in noise through the whole assistant, with and without the enhancement |
| `soundspy evaluate voice [--part speed \| names]` | how fast the voice is computed; how often names are recognised |
| `soundspy assistant warm-cache [--file ...]` | before a demonstration: asks its questions once, so that their searches are stored for a day |
| `soundspy report [--rerun]` | regenerate `docs/evaluation.md` and `docs/figures/` from the stored results |
| `soundspy data paths \| download \| prepare \| stats \| mix \| preview \| cache` | training data on `D:/SoundSpyData` |
| `soundspy train detection \| extraction [--smoke \| --resume]` | training |
| `soundspy db rebuild` | rebuild the app database from the sidecar files |

Training data and models (large files go to **drive D:**, `paths` in `backend/configs/default.yaml`;
FSD50K needs 7-Zip: `winget install 7zip.7zip`):

```powershell
soundspy data download ontology esc50 fsd50k librispeech; soundspy data prepare
soundspy data mix --split all; soundspy data cache --task extraction --split all
soundspy train detection; soundspy train extraction       # hours each; --resume continues
soundspy evaluate extraction --method hybrid              # about an hour, the graphics card busy
```

ESC-50 is CC BY-NC; FSD50K clips carry per-clip CC licences, some non-commercial; LibriSpeech is
CC BY 4.0. Fine for this university project; review before any public or commercial use.

## Troubleshooting

**First of all: `soundspy doctor`**, or **System check** at the top right of the page. It finds most of the problems below
and gives the command that fixes them.

- **Quiet, choppy or "pumping" microphone, or digital silence**: switch **off** Windows audio
  enhancements / Voice Clarity for the microphone (Settings > System > Sound > the microphone >
  Properties), then `soundspy check-mic`.
- **Howling**: Listen on with laptop speakers feeds the sound back into the microphone. Use
  headphones (the page asks once).
- **"Unanticipated host error" / headphones plugged in later do not work**: press **Rescan
  devices** on the page (or restart the session); PortAudio keeps old device handles otherwise.
- **The session stops with "the output device stopped playing" or "no audio from ..."**: the
  headphones or the microphone were unplugged; plug them back in and press **Restart**.
- **No sound types are recognised, or only *Speech* can be extracted**: the two models trained in this project are
  missing; step 3 of the setup.
- **The Assistant cannot start: model missing**: `soundspy data download whisper` (once).
- **"Ollama isn't running"**: start Ollama from the Start menu and ask again; nothing else has to be
  restarted. Questions are written down in the meantime.
- **"The language model ... is not installed"**: `soundspy llm pull`. Was it installed before? Then
  Ollama is looking in another folder: `soundspy llm status` prints the commands.
- **The computer runs out of memory after many questions; a question now and then waits 10 s**: Ollama keeps old
  questions, up to 8 GB. Step 4 of the setup switches that off (`LLAMA_ARG_CACHE_RAM`).
- **"I can't reach the internet right now, so this is from memory and may be wrong"**: web questions need the
  internet. Everything else works without it.
- **"Not recording: only ... GB are free"**: below 1 GB nothing more is recorded; a warning comes below 5 GB
  (`disk` in `backend/configs/default.yaml`).
- **Answers are slow**: `soundspy llm status` while the assistant runs; "on the graphics card" must be
  100 %. Close other programs that use the card (games, video editors).
- **"Web search limit reached; using Wikipedia"**: the search service allows about 50 searches a day
  without an account. Wikipedia is used until the next day; it is weak on prices, news and versions. Before a
  demonstration run `soundspy assistant warm-cache`. An account's key goes into the environment variable
  `FIRECRAWL_API_KEY`, never into a file of the project.
- **"(the sources don't state this)" in an answer**: the model wrote a figure that is on none of the pages, so the program
  took it out. The amber line names it.
- **Speak answers is grey**: `soundspy data download tts` (once). **The voice starts late or has gaps**: plug the laptop in.
- **The Assistant writes the wrong words**: play *Raw* and *Enhanced* under the question; the switch
  *Enhance my voice* chooses which one is recognised.
- **Port 8765 in use**: another Sound Spy is still running (close its window), or start with
  `soundspy app --port 8766`. Port 8000 is taken by Docker/WSL on the development laptop, hence
  8765.
- **"the page is not built yet"**: `cd frontend; npm install; npm run build`.
- **Running tests next to an evaluation**: hide the graphics card from the tests with
  `$env:CUDA_VISIBLE_DEVICES='-1'` (an empty value does **not** hide it on Windows); never run
  PyTorch tests next to a training run.
- **`measure-latency` finds no clicks**: unplug the headphones, raise the volume a little, check
  that the microphone is not muted.
- **"Something unexpected happened"**: the details are in `data/logs/soundspy.log` (rotating, 5 files of 1 MB).

## Architecture in short

- **Backend** (`backend/`, Python 3.11, package `soundspy`): owns all audio I/O. A streaming
  engine runs chunk-based `Processor`s (channel reducer, extractor) and `SideProcessor`s
  (detector, analyzers) on a worker thread; FastAPI exposes REST (`/api/*`) and a WebSocket
  (`/ws/session`) for live events, and serves the built page (`soundspy app`); SQLite indexes
  the recordings and processing runs (the JSON sidecars are the truth).
- **Assistant**: push-to-talk → the speech enhancer DeepFilterNet3 (always warm) → an utterance with
  pre- and post-roll → faster-whisper on its own thread → a turn on disk
  (`data/assistant/<session>/`) → the router and the agent, with two read-only tools (the state of this
  computer, web search) → a language model in Ollama (local HTTP, streamed) → the answer, word by
  word on the page, with its sources, and sentence by sentence through a voice on the processor (Kokoro). One mode's models
  are in memory at a time.
- **Frontend** (`frontend/`, React + TypeScript + Vite + Tailwind + Zustand): tabs, controls and
  visualizations. It never captures the microphone or plays live audio.
- **Extraction**: *Hybrid* (default): Speech alone through the speech enhancer DeepFilterNet3
  with its own gate, every other selection through the fine-tuned Waveformer with a gate the
  detector closes; *Neural*: the Waveformer alone; *Baseline*: a detector-gated Wiener filter.
  Detection: EfficientAT mn10 fine-tuned on the project's mixtures. Ideas from SemanticHearing
  (Veluri et al., UIST 2023).

## Layout

- `start.ps1` — one-command start (`soundspy app`)
- `backend/` — `pyproject.toml`, `requirements-lock.txt`, `configs/` (global, classes, device
  profiles, detection, extraction, asr, assistant, llm, tts, health check, licences), `src/soundspy/`, `tests/`
- `frontend/` — Vite app (`src/`, `tests/`; `dist/` = the built page, git-ignored)
- `docs/` — evaluation (generated), report material, demo script, architecture, decision log, literature,
  figures and screenshots
- `experiments/` — one folder per training or evaluation run (results tracked, checkpoints and
  logs ignored); `e2e/` = the assistant in noise, `realtime/` = delay, long runs, start-up; `dates.json` =
  when each result was measured
- `data/`, `models/`, `outputs/` — git-ignored working data (`data/soundspy.db` the database,
  `data/raw` own recordings, `data/benchmark*` the real-room sessions, `data/assistant/` the
  assistant's conversations, `data/user_settings.json`
  the page's stored choices, `data/logs/` the server log)
- `D:/SoundSpyData/` — datasets, clip index, mixture recipes, model caches, Ollama's language
  models (outside the repository)
- `project_insights.md` — how the app works, in plain language (with the third-party code)
