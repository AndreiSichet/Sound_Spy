# Sound Spy

University project (Telecommunications, UTCN). Sound Spy is a desktop-local web app that
listens through the laptop microphone and lets you **choose what to hear**: the chosen sound
types are kept, everything else is turned down, live on your headphones. The same technique
cleans your voice for a local **voice assistant**.

| Tab | You... | The app... | Status |
|---|---|---|---|
| **Sound Focus** | select one or more sound types | detects what is there and keeps only the selected types | **done** (steps 01-08) |
| **Assistant** | hold a button (or Space) and ask | separates your voice from the room, writes the question down and answers it with a local language model, with facts about the laptop or from the web (with sources) where needed; it can speak the answers and keep a transcript | **done** (steps 09-12); the final evaluation is step 13 |

All models run on the laptop and no sound leaves it. Only a web search uses the internet: its search
words go to a search service, without personal data or figures read on the computer.

New to the project? [project_insights.md](project_insights.md) explains everything in plain
language. Results for the report: [docs/evaluation.md](docs/evaluation.md) · demo script:
[docs/demo.md](docs/demo.md) · architecture: [docs/architecture.md](docs/architecture.md) ·
decisions: [docs/decisions.md](docs/decisions.md).

## Quick start

Once installed (next section), start the whole app with one command from the project folder:

```powershell
.\start.ps1
```

It starts the backend, serves the page at **http://127.0.0.1:8765/** and opens it in your
browser; the models load in the background (about 10 s after a fresh start). Stop it with
**Ctrl+C** in that window. If PowerShell refuses to run scripts:
`powershell -ExecutionPolicy Bypass -File .\start.ps1` (no admin rights needed).

On the **Sound Focus** tab: press **Start**, put on **headphones**, tick **Listen**, and click the
sound types you want to keep (Speech, Music, ...). **Space** switches Bypass (the unprocessed
sound) on and off, **M** mutes.

On the **Assistant** tab: press **Start**, hold the round button or **Space**, ask in English, let
go. Your question appears as text, the answer below it while it is written. Pressing again (or **Stop
answering**) interrupts it; **New conversation** makes the assistant forget what was said. Ask about the
laptop ("How much space is left on drive D?") or about the world ("What is the latest version of Blender?"): the
steps and the numbered sources are shown. **Auto / Search the web / Don't search** decides about the internet.
**Speak answers** (off at first) reads them aloud; holding the button silences the voice at once. **Transcript mode** keeps
the conversation as a document: **Download PDF** or **Markdown**. **Past conversations** can be opened and deleted.

## First-time setup

Windows 11, Python **3.11** (use the `py -3.11` launcher: a newer default `python` is not
supported), Node.js 22+ LTS, an NVIDIA graphics card for the Neural / Hybrid methods.

```powershell
# backend: PyTorch first from the CUDA wheel index, then the project (see backend/requirements-lock.txt)
cd backend
py -3.11 -m venv .venv
.venv\Scripts\pip install "torch==2.11.0+cu126" "torchaudio==2.11.0+cu126" --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -e ".[api,data,ml,asr,tools,tts,dev]"
.venv\Scripts\soundspy data download deepfilternet   # the speech enhancer (8 MB, to D:)
.venv\Scripts\soundspy data download whisper         # the assistant's speech recognition (to D:)
.venv\Scripts\soundspy data download tts             # the assistant's voice (350 MB, to D:)

# the assistant's language model runs in Ollama (https://ollama.com/download/windows, once).
# Keep its models on D:, then quit Ollama (icon next to the clock > Quit), start it again, and:
[Environment]::SetEnvironmentVariable('OLLAMA_MODELS', 'D:\SoundSpyData\ollama\models', 'User')
.venv\Scripts\soundspy llm pull                      # downloads the model, checks its weights
.venv\Scripts\soundspy llm status                    # running? on D:? on the graphics card?

# frontend: build the page once (and after changing it)
cd ..\frontend
npm install
npm run build
```

The trained models (`experiments/det_mn10_v1`, `experiments/tse_waveformer_v1`) are produced by
the training commands below; without them the app still runs with the Baseline method and says
which parts are missing. `backend/requirements-lock.txt` lists the exact versions of a working
environment (`pip install -r requirements-lock.txt` after the torch line).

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
| `soundspy app` | the whole app: API + the built page + model preloading, opens the browser (`start.ps1`) |
| `soundspy serve` | the API alone (development, with `npm run dev`) |
| `soundspy devices` · `check-mic [--meter]` | which microphone the profile uses; a 5 s level check |
| `soundspy record --seconds 10 --label x` | record into `data/raw` (WAV + JSON sidecar) |
| `soundspy measure-latency [--all]` | the real delay, measured acoustically (laptop speakers, headphones off, low volume) |
| `soundspy soak --minutes 30` | a long muted live session: underruns, RTF, delay, RAM, VRAM every minute |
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

- **Quiet, choppy or "pumping" microphone, or digital silence**: switch **off** Windows audio
  enhancements / Voice Clarity for the microphone (Settings > System > Sound > the microphone >
  Properties), then `soundspy check-mic`.
- **Howling**: Listen on with laptop speakers feeds the sound back into the microphone. Use
  headphones (the page asks once).
- **"Unanticipated host error" / headphones plugged in later do not work**: press **Rescan
  devices** on the page (or restart the session); PortAudio keeps old device handles otherwise.
- **The session stops with "the output device stopped playing" or "no audio from ..."**: the
  headphones or the microphone were unplugged; plug them back in and press **Restart**.
- **The Assistant cannot start: model missing**: `soundspy data download whisper` (once).
- **"Ollama isn't running"**: start Ollama from the Start menu and ask again; nothing else has to be
  restarted. Questions are written down in the meantime.
- **"The language model ... is not installed"**: `soundspy llm pull`. Was it installed before? Then
  Ollama is looking in another folder: `soundspy llm status` prints the commands.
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
- **Logs**: `data/logs/soundspy.log` (rotating, 1 MB x 5) keeps the server's lines.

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
  profiles, detection, extraction, asr, assistant, llm, tts), `src/soundspy/`, `tests/`
- `frontend/` — Vite app (`src/`, `tests/`; `dist/` = the built page, git-ignored)
- `docs/` — evaluation (generated), demo script, architecture, decision log, figures
- `experiments/` — one folder per training or evaluation run (results tracked, checkpoints and
  logs ignored); `experiments/realtime/` = latency, soak, start-up measurements
- `data/`, `models/`, `outputs/` — git-ignored working data (`data/soundspy.db` the database,
  `data/raw` own recordings, `data/benchmark*` the real-room sessions, `data/assistant/` the
  assistant's conversations, `data/user_settings.json`
  the page's stored choices, `data/logs/` the server log)
- `D:/SoundSpyData/` — datasets, clip index, mixture recipes, model caches, Ollama's language
  models (outside the repository)
- `project_insights.md` — how the app works, in plain language (with the third-party code)
