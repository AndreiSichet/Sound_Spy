# Architecture

The precise technical reference: layers, contracts, protocols, step plan. For a plain-language
explanation of how the app works (with a glossary), read
[`project_insights.md`](../project_insights.md) first. State: version 1.0.0 (step 13, the last one). "Step NN"
says when a part was added; what is described here is what exists.

## Runtime picture

```
                 ┌──────────────────── Python backend (FastAPI, 127.0.0.1:8765) ────────────────────┐
 Microphone ──► AudioSource ──► Engine (worker thread, chunk by chunk)                               │
 (or WAV file)   (io/)          │                                                                   │
                                ├─► Extractor         keeps target classes, attenuates the rest ──► AudioSink ──► headphones
                                ├─► Detector  (side)  classes present + confidence   ─┐             │
                                ├─► UtteranceRecorder (side, Assistant mode)           ├─► events ──► WebSocket
                                │        └─► ASR thread ─► Whisper ─► turn on disk                   │
                                │              └─► LLM thread ─► Agent ─► Ollama (own process,       │
                                │                                │         127.0.0.1:11434, HTTP)    │
                                │                                └─► tools, read-only: this computer,│
                                │                                    web search (the only internet)  │
                                └─► Analyzer  (side)  levels, spectrogram columns     ─┘             │
                                                                                                    │
 REST API: devices, config, session start/stop, target, recordings, processing ◄── SQLite (SQLAlchemy)
                 └──────────────────────────────────────────────────────────────────────────────────┘
                               ▲  HTTP + WebSocket (Vite dev proxy: /api, /ws)
                               │
                 React + TypeScript app (Vite, localhost:5173 in dev): tabs, controls, visualizations
```

### Layers

| Layer | Package | May import |
|---|---|---|
| Contracts | `soundspy.core` | numpy only |
| Engine | `soundspy.engine` | `core` |
| Stages | `io`, `dsp`, `analysis`, `detection`, `extraction` | `core`, `engine`, `dsp` |
| Assistant | `asr` (recognition), `llm` (Ollama client), `tts` (the voice), `assistant` (push-to-talk, workers, router, agent, memory, citations, storage, transcripts), `assistant.tools` (read-only tools) | `core`, `engine` (contracts), `dsp`, `io.speaker_sink` (`tts` only), `config` |
| Offline jobs | `data`, `training`, `cli` | the library |
| API | `soundspy.api` (FastAPI, SQLAlchemy) | everything above |
| UI | `frontend/` | only `/api/*` and `/ws/session` |

The library never imports `soundspy.api`, FastAPI, Starlette or SQLAlchemy
(`backend/tests/test_smoke.py` enforces this both statically and at import time).

### Core contracts (`soundspy.core`)

- `AudioBuffer(samples, sample_rate, metadata)`: float32 `(frames, channels)`, always 2-D,
  validated on construction; `num_frames`, `num_channels`, `duration_s`. No channel reduction.
- `TargetSpec(labels, attenuation_db=30)` (the API fills in `extraction.default_attenuation_db` = 15
  when a client sends none): the only way to say what to keep. Sound Focus sets `labels` from the
  class buttons (empty = pass everything); the assistant's chain always gets the speech route's
  labels and `assistant.attenuation_db`. `validate(label_set)` rejects unknown labels.
- Events (all carry `t`, seconds since session start): `Detection`, `LevelFrame`,
  `SpectrogramFrame`, `EngineStatus`, …; step 09: `PushToTalkEvent`, `TranscriptEvent`;
  step 10: `AnswerStartEvent`, `AnswerDeltaEvent`, `AnswerDoneEvent`, `AnswerErrorEvent`; step 12: `TtsEvent`.
- `LabelSet` / `ClassDef`: ordered classes from `configs/classes.yaml`. Each class has an
  internal ID (the key; used by code, models and the DB; never renamed), a `display_name` (UI),
  a `description` (tooltip) and `audioset` names (dataset building only, never shown to users).
  Key order = multi-hot index: append new classes, never reorder.

### Engine (`soundspy.engine`)

- `Processor` (main path): `configure(sr, ch) -> out_ch`, `set_target`, `process(chunk)`, `reset`.
- `SideProcessor` (observer): `configure`, `set_target`, `observe(chunk) -> [Event]`, `reset`.
- `ProcessorChain(main, side)`: side processors observe the **input** chunk; main processors run
  in order; channel counts propagate through `configure`.
- `Mode` → stage kinds: SEMANTIC (tab **Sound Focus**) = extractor + detector + analyzer;
  ASSISTANT (step 09) = the speech route alone + input analyzer (levels) + utterance recorder.
- Offline processing = feeding a file through the same chain chunk by chunk.

## Concurrency model

```
sounddevice input callback ──► bounded input queue ──► engine worker thread ──► output queue ──► sounddevice output stream
                                                              │
                                                              └─ side events ──► loop.call_soon_threadsafe ──► asyncio loop ──► WebSocket broadcast
```

- The `sounddevice` callback only copies blocks into a bounded queue (no processing in the
  callback). When the worker falls behind, the oldest chunk is dropped and counted.
- The **engine worker thread** chunks the input (`engine/buffers.py`), runs the
  `ProcessorChain` and pushes output chunks to the sink's queue.
- Side-branch results (detections, levels, spectrogram columns, push-to-talk states, transcripts) are handed to the
  asyncio event loop with `loop.call_soon_threadsafe` and broadcast by the WebSocket
  `ConnectionManager` to all connected clients.
- **One active session at a time.** Target changes arrive via REST (`PUT /api/session/target`)
  or WebSocket (`set_target`) and are applied atomically by the worker at the next chunk
  boundary (`ProcessorChain.set_target` is called only from the worker thread).

### Session lifecycle (step 03)

```
SessionManager.start(request)                                   (API thread pool, under a lock)
   ├─ build_chain(mode)        SEMANTIC: [ChannelReducer(mean) → extractor=Passthrough] + [Analyzer]
   ├─ source                   MicSource(resolve_input(profile), capture)  |  FileSource(path, realtime, loop)
   ├─ output                   SpeakerSink(resolve_output(output.device), output)  (None if unavailable)
   └─ Session.start()          source.open → chain.configure(sr, ch) → output.open(sr, out_ch)
                               → worker thread "soundspy-session" → status event

worker loop, per chunk (engine.chunk_ms = 20 ms):
   apply pending target / monitor  →  chain.process(chunk)  →  output.write(out) if monitoring
   →  recorder.write(chunk) (raw input, under _rec_lock)  →  emit events  →  status every 1 s,
   warning if p95 RTF > engine.rtf_warning over engine.rtf_window_s, for two windows on end

Session.stop()  (idempotent)    set stop flag → source.close() (unblocks the worker) → join
                                → close output → finish an active recording → status "idle"
worker error                    state "error" + message → status event → release devices;
                                never propagates to the API process
app shutdown (lifespan exit)    SessionManager.shutdown() stops the session: no thread outlives the app
```

**Since step 08** (`engine/session.py`): `Session(source, chain | None, …, chain_factory=,
prepare=, output_channels=)`. `start()` (caller's thread) opens the source and the output with
`output_channels` (WASAPI streams must open on the thread that initialised PortAudio; an output
failure becomes a warning and Listen unavailable, as before), sets state **`warming`** and starts
the worker. The worker's `_warm_up()`: `prepare(progress, stopping)` (the `SessionManager` passes
`ModelPreloader.wait`), `chain = chain_factory()` if none was given, `chain.configure`, the output
channel check (`SessionError`), pending changes, `raise_thread_priority(engine.thread_priority)`
(`engine/cpu.py`: MMCSS "Pro Audio" → `"mmcss"`, else `THREAD_PRIORITY_HIGHEST` → `"high"`),
`chain.start()` (models run once on this thread), `gc.collect(); gc.freeze()`; then `_loop()`
sets `running` and `warmup_s`. The output plays silence (prebuffer) until then. `stop()` during
warming is honoured between the steps; `_close_after_stop()` in `finally` closes everything
whatever happened. `active` = running or warming (targets, monitor, bypass and recording accept
both). `wait_until_running(timeout)`; `latency_parts` = input / chunk / chain / queue / output ms.

**Thread → asyncio bridge.** `Session` calls `on_event(event)` on the worker thread.
`SessionManager._on_event` only calls `loop.call_soon_threadsafe(self._publish, event)` (the loop
captured in the lifespan) and returns. `_publish` runs on the event loop, converts the event to a
`WsMessage` and puts it into every client's queue. Each WebSocket client has a bounded
`ClientQueue` (`api.ws_client_queue` = 64) drained by its own sender task; when full, the oldest
`levels` / `waveform` / `spectrogram` message is dropped, `status` / `warning` / `error` never.

**Input backpressure.** `MicSource` drops the oldest chunk when its queue
(`capture.queue_chunks` = 32) is full and counts it (`dropped_chunks`). **Output.** `SpeakerSink`
plays after `output.prebuffer_chunks` (2), drops the oldest above `output.max_queue_chunks` (8),
plays silence and counts an underrun when empty, then re-prebuffers; gain → 1→N upmix →
peak limiter (instant attack, `limiter_release_ms` release, `limiter_ceiling_dbfs` ceiling, final
hard clip).

## WebSocket protocol (`/ws/session`)

Every message, in both directions, uses one envelope:

```json
{"type": "status" | "levels" | "waveform" | "spectrogram" | "detections"
         | "run" | "warning" | "error" | "set_target" | "set_bypass" | "set_method"
         | "set_gate" | "ptt_start" | "ptt_stop" | "ask" | "set_enhancement"
         | "ptt" | "transcript" | "cancel" | "new_conversation" | "answer_start"
         | "answer_step" | "answer_delta" | "answer_done" | "answer_error" | "tts"
         | "set_speech" | "speak" | "stop_speech" | "set_transcript",
 "t": 12.34,
 "payload": { ... }}
```

- `t`: seconds since session start (0.0 when no session is running).
- `payload` = the event's fields without `t`:

| type | direction | payload | rate (step 03 defaults) |
|---|---|---|---|
| `status` | server → client | `EngineStatus`: `state`, `mode`, `device`, `sample_rate`, `channels`, `message`, `source`, `output_device`, `monitoring`, `muted`, `gain_db`, `recording`, `recording_seconds`, `latency_ms`, `chunk_ms`, `chunks_processed`, `proc_ms_mean`, `proc_ms_p95`, `rtf_p95`, `input_overflows`, `output_underruns`, `dropped_chunks`, `output_dropped`, `detector` (`{model, device, hop_s, latency_ms, skipped}` or null, step 05) | on connect, on every change, 1/s while running (`engine.status_interval_s`), 1 per 2 s heartbeat when idle |
| `levels` | server → client | `LevelFrame`: `rms_dbfs[]`, `peak_dbfs[]`, `clipping[]` (per input channel, 0.1 dB) | 20/s (`analysis.levels_hz`) |
| `waveform` | server → client | `WaveformFrame`: `mins[]`, `maxs[]` (64 pairs, mono mix) | 25/s (`analysis.waveform_hz`) |
| `spectrogram` | server → client | `SpectrogramFrame`: `magnitudes_db[]` (128 mel bands, floor −100), `freq_min_hz`, `freq_max_hz` | 25/s (`analysis.spectrogram_hz`) |
| `detections` | server → client | `DetectionFrame`: `probabilities` (every class, smoothed) and `active` (class IDs, threshold + hysteresis); `t` = end of the analysed 1 s window | every `detection.live.hop_s` (0.25 s) while a detector runs (step 05) |
| `ptt_start`, `ptt_stop` | client → server | `{}`; step 11: `{"web"?: "auto" \| "on" \| "off"}` (at stop: omitted = as at the start) | step 09: the talk button; `error` without a running assistant session |
| `ask` | client → server | `{"text"}`; step 11: `web?` as above | step 09: a typed question (≤ 2000 characters) |
| `set_enhancement` | client → server | `{"enabled": bool}` | step 09: which version of the next utterances is recognised; replied with `status` |
| `ptt` | server → client | `PushToTalkEvent`: `state` (`idle` \| `listening` \| `transcribing`), `pending`, `message` | step 09: on every change; never dropped |
| `transcript` | server → client | `TurnModel`: the stored turn itself (fields below) | step 09: once per question; never dropped |
| `cancel`, `new_conversation` | client → server | `{}` | step 10: stop the answer / start an empty conversation (new session id); replied with `status` |
| `answer_start` | server → client | `{turn_id, session_id, model}` | step 10: the language model has the question |
| `answer_step` | server → client | `{turn_id, step: {id, kind: system \| search \| read \| sources, text, state: running \| done \| failed, elapsed_s}, sources[]}`; the same `step.id` replaces the line; `sources` filled once (`kind: sources`) as soon as they are known | step 11: between `answer_start` and the text; never dropped |
| `answer_delta` | server → client | `{turn_id, offset, text}`: the next piece; `offset` = characters sent before it | step 10: ≤ 20/s; never dropped (a page that joined midway sees a gap in `offset`) |
| `answer_done` | server → client | `{turn_id, session_id, answer}` (`AnswerModel`, fields below) | step 10: complete, or stopped (`answer.interrupted`) |
| `answer_error` | server → client | the same + `message` for the user | step 10: no (complete) answer |
| `tts` | server → client | `{state: idle \| loading \| preparing \| speaking, turn_id, sentence, message}`; `sentence`: the number of the piece being heard; `message`: why nothing is heard (shown as a warning) | step 12: on every change; never dropped |
| `set_speech` | client → server | `{enabled?, voice?, speed?}` | step 12: kept for the program's lifetime, also without a session; replied with `status` |
| `speak`, `stop_speech` | client → server | `{turn_id}` / `{}` | step 12: say a stored answer (of any conversation) / silence; `error` without a running assistant session |
| `set_transcript` | client → server | `{enabled, include_earlier}` | step 12: transcript mode; `include_earlier: false` starts with the next question |
| `run` | server → client | `RunModel` (`run_id`, `recording_id`, `labels`, `attenuation_db`, `method`, `status`, `error`, `output_path`, `duration_s`, `processing_seconds`, `info`) | on every state change of an offline processing run (step 06); never dropped |
| `set_bypass` | client → server | `{"enabled": bool}` | stored, forwarded to the session; replied with `status` (step 06) |
| `set_method` | client → server | `{"method": "neural_tse" \| "mask_baseline"}` | the extraction method of the **next** session; replied with `status`, or `error` while a session runs (step 07) |
| `set_gate` | client → server | `{"enabled": bool}` | the neural output gate of the **next** session; replied with `status`, or `error` while a session runs (step 07b) |
| `warning` | server → client | `{"code", "message"}` (e.g. `rtf_high`) | when needed, ≤ 1 per `rtf_window_s` |
| `error` | server → client | `{"message": "..."}` | reply to a bad client message |
| `set_target` | client → server | `TargetSpec`: `labels[]`, `attenuation_db` | validated against `LabelSet`, stored, forwarded; replied with `status` |

Step 06: `levels` / `waveform` / `spectrogram` payloads carry `source`: `"input"` (the input
`Analyzer`) or `"output"` (the `post_side` analyzer on the chain output), so each exists twice at
its rate. `status` carries `bypass` and `extraction` (`{method, latency_ms, gating,
target_active}`); `latency_ms` includes the chain's algorithmic latency.

Step 07: the output analyzer no longer produces `waveform` (output = `levels` + `spectrogram`).
`status` carries `extraction_method` (the method chosen for sessions) next to
`extraction.method` (what really runs: after a fallback they differ), and for the neural method
`extraction` also has `device`, `model`, `model_ms`, `model_ms_p95` (time of one model call)
and `compiled`.
`warning` code `extraction_fallback`: neural was chosen but its model is unavailable, the
baseline runs. `set_target` without `attenuation_db` uses `extraction.default_attenuation_db`.

Step 10: `status.assistant.llm` = `{state, message, model, remembered, dropped}`; `state`: `off` (no
`llm` configured) \| `loading` \| `ready` \| `generating` \| `not_running` \| `missing` \| `timeout` \|
`failed`; `message` says what the user can do; `remembered` / `dropped` = earlier turns the model
still sees / no longer sees. Step 11: `web_search` (bool): a search provider is configured. Step 12: `speech` =
`{available, message, enabled, voice, speed, state, turn_id, sentence}`, `transcript` = `{enabled, first}`.

Step 07b: `status` carries `extraction_gate` (the gate chosen for sessions) and
`output_drained` (how often the speaker queue was emptied back to its cushion); for the neural
method `extraction` also has `gate` (on / off) and `gate_closed` (share of model steps with more
than half of the gate's depth applied).

On connect the server sends a `status` message, then a `status` heartbeat every
`api.ws_heartbeat_s` seconds (2 s). Unknown or malformed client messages get an `error` reply;
the client ignores unknown types with a console warning.

## REST API

| Route | Step |
|---|---|
| `GET /api/health`, `GET /api/config` | 01; step 07: config also returns `extraction_methods` (`[{name, display_name, available, reason}]`), `default_method` (after the fallback) and `default_attenuation_db`; step 07b: `default_gate` |
| `GET /api/devices` | 02: 200 with `resolved_input: null` + `error` if the profile does not resolve; 503 if PortAudio is unavailable |
| `GET /api/recordings` | 02: re-indexes `data/raw`, newest first |
| `GET /api/session` | 03: status, idle if none |
| `POST /api/session/start` | 03: `{mode, source: {type: mic\|file, path, loop}, monitor, method?}`; 409 running, 400 bad mode/source (file paths must be inside the project root), 503 no audio backend. `method` (step 07) and `gate` (07b) apply to this session only |
| `POST /api/session/stop` | 03: idempotent |
| `PUT /api/session/target` | 03: `TargetSpec`, 422 unknown label; `attenuation_db` optional (default 15, echoed back) |
| `PUT /api/session/monitor` | 03: `{enabled, gain_db ∈ [−40, 12], muted}`; 409 no output device |
| `POST /api/session/record/start`, `/record/stop` | 03: 409 no session / (not) recording; stop syncs the index and returns the `Recording` |
| `GET /api/recordings/{id}`, `GET /api/recordings/{id}/audio` | 03: `audio/wav`, 404 if missing |
| `POST /api/recordings/{id}/detect` | 05: offline detection timeline; 413 above `detection.offline.max_seconds`, 503 no model |
| `PUT /api/session/bypass` | 06: `{enabled}`; kept between sessions |
| `PUT /api/session/method` | 07: `{method: neural_tse \| mask_baseline}`; kept between sessions; 409 while a session runs |
| `PUT /api/session/gate` | 07b: `{enabled}`: the neural output gate; kept between sessions; 409 while a session runs |
| `POST /api/recordings/{id}/process` | 06: `{labels (>= 1), attenuation_db?, method?}` → 202 + `RunModel` (`pending`), processed by the one-job worker; 404 file gone, 413 above `extraction.offline.max_seconds`, 422 unknown label, 503 the method's model is missing (neural checkpoint, or the detection model for the baseline). Step 07: `method` = `neural_tse` \| `mask_baseline`, default = the configured method if it can run, else the baseline. Step 07b: `gate?` (neural; default `extraction.neural_tse.gate.enabled`) |
| `GET /api/recordings/{id}/runs` | 06: runs of a recording, newest first |
| `GET /api/runs/{run_id}`, `GET /api/runs/{run_id}/audio` | 06: 404 unknown; audio 409 unless `done` |
| `POST /api/devices/rescan` | 08: `refresh_devices()`, answers like `GET /api/devices`; 409 while a session is active |
| `GET /api/devices` (08) | adds `selected_output` (the device the next session plays to) and `output_setting` (the stored choice) |
| `GET /api/settings`, `PUT /api/settings/output-device` | 08: `{output_device}` from `data/user_settings.json`; PUT `{device: int \| str \| null}`, checked against the output list (400), 409 while active; applied to `config.output.device` at once and at every start (`apply_user_settings`) |
| `GET /api/models` | 08: `ModelPreloader.status()`: `state` idle \| loading \| ready \| error, `current`, `done`/`total`, `steps[{name, seconds, error}]`, `memory` (after loading), `resources` (now: `ram_mb`, `vram_allocated_mb`, `vram_reserved_mb`) |
| `GET /api/latency` | 08: `experiments/realtime/latency_latest.json` (`MeasuredLatencyResponse`), 404 if never measured |
| `POST /api/session/start` `{mode: "assistant"}` | 09: the assistant's session; 400 with the reason when the recognition model is missing. Without the speech enhancer it starts and warns (`enhancement_unavailable`): the raw voice is recognised |
| `GET /api/assistant/sessions`, `/{id}` | 09: the stored sessions (index synced first) / one with its turns; 404 |
| `GET /api/assistant/turns/{id}/audio?kind=enhanced\|raw` | 09: `audio/wav`; 404 unknown or not stored |
| `POST /api/assistant/ptt/start`, `/ptt/stop`, `POST /api/assistant/ask`, `PUT /api/assistant/enhancement` | 09: the same as the WebSocket messages, answering the status; 409 without a running assistant session (except enhancement, which is remembered) |
| `POST /api/assistant/cancel`, `POST /api/assistant/new-conversation` | 10: the same as the WebSocket messages; 409 without a running assistant session |
| `GET, PUT /api/assistant/speech` | 12: `{available, message, enabled, voice, speed, voices[{key, title}], speed_range}`; PUT `{enabled?, voice?, speed?}`; works without a session; 409 unknown voice, speed out of range, voice not installed |
| `POST /api/assistant/speak` `{turn_id}`, `POST /api/assistant/speech/stop`, `PUT /api/assistant/transcript` | 12: the same as the WebSocket messages |
| `GET /api/assistant/sessions/{id}/transcript.md`, `/transcript.pdf` | 12: the document as a download; made on the spot without transcript mode; 404, PDF 503 when its packages are missing |
| `DELETE /api/assistant/sessions/{id}?confirm=true` | 12: 204; deletes the folder of the session for good; 400 without `confirm`, 404 unknown or not the name of a session, 409 the running one or a file in use |
| `GET /api/system/check?verify=&network=` | 13: `{state, checks[{id, title, state: ok\|warning\|error, text, fix[]}], checked}`: the same list as `soundspy doctor`; `verify` compares the model files with their SHA-256 (left out while a session runs), `network` asks the search services |
| `GET /api/about` | 13: version, models in use, licences (`configs/third_party.yaml`), links to the documents |
| `GET /{path}` | 08, `soundspy app` only (`create_app(frontend=…)`, `api/static.py`): `frontend/dist`, `SPAStaticFiles` falls back to `index.html` except below `api/` and `ws/`; mounted after every API route |

Interactive docs: http://127.0.0.1:8765/docs.

## Audio capture: from device to chunks

```
backend/configs/devices/<profile>.yaml
        │  device / hostapi / sample_rate / raw_channels   (validated: config.ConfigError)
        ▼
io/devices.resolve_input(profile) ──► ResolvedInput
        │  device (WASAPI twin preferred), open_channels = max(raw_channels)+1 or all,
        │  channel_indices to keep, sample_rate (native unless set), wasapi_auto_convert
        ▼
io/mic_source.MicSource ── one sd.InputStream, callback on PortAudio's thread:
        │     indata[:, raw_channels]  (hardware selection, not a downmix)
        │     drop leading digital zeros after open (≤ warmup_max_s; WASAPI start-up silence)
        ├──► read(seconds): fills a preallocated buffer, exactly round(seconds·sr) frames
        └──► chunks(n):     cuts fixed n-frame chunks into a bounded deque;
                            full → drop the OLDEST chunk (stats.dropped_chunks)
        no audio for 2 s → MicStallError; close() / leaving chunks() always stops the stream

io/file_source.FileSource ── same interface from a WAV (raw_channels applied if a profile is
        given; last chunk zero-padded with metadata["valid_frames"]; realtime= and loop= options)
io/file_sink.FileSink ── writes chunks incrementally (32-bit float WAV), honours valid_frames
```

**Host-API twins.** On Windows each physical device is listed once per host API. When the
profile names no host API, the twin on the most preferred one is chosen: WASAPI → DirectSound →
MME → WDM-KS (then Core Audio, ALSA). MME truncates names to 31 characters, so twins are matched
case-insensitively on the first 31 characters. WASAPI streams are opened with
`WasapiSettings(auto_convert=True)` so a non-native `sample_rate` is accepted.

**Drop-oldest.** In live use fresh audio matters more than complete audio: a consumer that falls
behind gets the newest chunks, and the drop is counted rather than hidden.

## Recordings: the sidecar is the source of truth

`io/storage.save_recording` writes `<label|rec>_<YYYYmmdd-HHMMSS-mmm>.wav` (32-bit float, native
rate, every kept channel) and a JSON sidecar with the same stem (device, host API, profile,
channel indices, label, notes, overflows, app version, …). Files are created exclusively, so
nothing is ever overwritten.

The database is only an **index** of the sidecars. `api/services/recordings.sync_recordings` runs
on API startup and on every `GET /api/recordings`: it adds a row for every unindexed sidecar,
marks a row **`missing`** while its WAV is gone but its sidecar remains (step 06; cleared when the
file returns), and deletes a row whose sidecar is gone (nothing describes it any more). The CLI
(`soundspy record`) writes files only and never touches the database, which keeps the library free
of SQLAlchemy and means a database can always be rebuilt from `data/raw/`. Paths are stored
relative to the project root; times in UTC (SQLite keeps no time zone).

## Database

SQLite at `data/soundspy.db` (SQLAlchemy 2.x, URL in `configs/default.yaml`). Since step 06 the
database is a **disposable index of sidecar files**: nothing is stored only in it.

- `recordings`: id, created_at, path (unique), duration_s, sample_rate, channels, device,
  profile, label?, notes, `missing`. Index of the sidecars in `data/raw/`.
- `processing_runs`: id, `run_id` (unique; the sidecar's stem), created_at, recording_id? →
  recordings (`SET NULL`), recording_path, labels (JSON), attenuation_db, method, activity_mode,
  status (`pending` | `running` | `done` | `failed`), error?, output_path?, duration_s?,
  processing_seconds?, info (JSON). Index of the run sidecars in `outputs/processed/`.
- `assistant_sessions` (step 09): id, created_at, path, turns, info; step 12: `questions` (turns that were understood), `transcript`.
- `meta`: key/value; holds `schema_version`.

**No migrations.** `db/models.SCHEMA_VERSION` (4) is bumped whenever a table changes.
`init_db()` compares it with the stored version: equal → nothing; different, or tables without a
version → `rebuild_db()` (reflect + drop every table, create the current schema), after which
`services/index.sync_all` re-reads the sidecars. `soundspy db rebuild` does the same on demand.
All indexing holds `INDEX_LOCK` (request threads and the run worker both index).

## Extraction (step 06, `soundspy.extraction`)

`dsp/stft.py`: `StftSpec(n_fft, hop)`, sqrt-Hann analysis + synthesis, frame `k` covers
`[k*hop - (n_fft - hop), k*hop + hop)`. `StreamingSTFT.push(chunk)` → `(k, channels, bins)`;
`StreamingISTFT.push(frames)` + `read(n)` returns exactly `n` samples; unity gain = input delayed
by `StftSpec.latency` = `n_fft` samples for any chunking. Offline `stft` / `istft`: same frames,
zero delay.

`MaskBaselineExtractor(Processor)` (1 channel; `configs/extraction/mask_baseline.yaml`): per
frame, `active = ActivitySource.active(labels, centre_s, now_s)`; gate position `o` (open ramp
`open_ms`, hold `hold_ms`, close ramp `close_ms`); noise `N` = recursive average
(`noise_alpha`) over frames confirmed inactive (`lag_s` guard) if younger than
`noise_max_age_s`, else `minstat_bias` × minimum of the smoothed power over `minstat_window_s`;
decision-directed `xi` (`dd_alpha`), Wiener gain `xi / (1 + xi)` floored at
`g_min = 10^(-attenuation_db / 20)`, smoothed (`gain_smoothing`); frame gain
`exp(m * (o * ln G + (1 - o) * ln g_min))`, `m` = ramp into/out of pass-through (empty labels =
unity gain, still through the STFT). No activity source → gate open, minimum statistics only.
`latency_samples = n_fft`.

`ActivitySource`: `LiveDetectorActivity(DetectionState)` (current decision; `lag_s` =
`noise_guard_s`), `TimelineActivity(labels, times, active, clock="centre" | "now")` (step
function; built by `centred_timeline` = offline, windows centred, zero-phase EMA + hysteresis,
and `causal_timeline` = the live detector's windows/EMA/hysteresis + `delay_s`),
`OracleActivity(class_activity, rate_hz)`. `engine/detection_state.DetectionState` is written by
`Detector._drain` and built per chain by `engine/factory.py`.

Chain (`SEMANTIC`): `main = [reducer, extractor]`, `side = [analyzer(input), detector]`,
`post_side = [analyzer(output)]`, `dry_after="reducer"`: `chain.dry` is the reducer's output
delayed by the latency of the later stages (aligned with the output); `Session.set_bypass(True)`
sends it to the sink instead of the output. `Processor.latency_samples` (default 0) sums to
`chain.latency_samples`, added to `Session.latency_ms`. While a session runs, long-lived objects
are frozen for the garbage collector (`gc.freeze()` at start, `gc.unfreeze()` on release).

Offline: `extraction/offline.py` (`run_offline` = block-wise `process` + flush, delay-compensated;
`extract_file`; `start_run` / `execute_run`), `io/runs.py` (run sidecars, atomic rewrite under a
lock, retry on a locked file), `api/services/runs.RunManager` (queue + one `soundspy-runs` thread,
`run` WS messages). Evaluation: `training/evaluate_extraction.py`, five systems (mixture,
timeline, live, oracle, IRM), outputs in `experiments/ext_<method>/` and
`outputs/eval/ext_<method>/`.

## Neural extraction (step 07)

**Model** (`extraction/models/waveformer/model.py`, adapted from Waveformer's `dcc_tf.py`, MIT):
`Net(label_len, L=32, enc_dim=512, num_enc_layers=10, dec_dim=256, num_dec_layers=1,
dec_buf_len=13, dec_chunk_size=13, out_buf_len=4)`, 44.1 kHz, mono in / mono out. Input conv
(kernel `3L`, stride `L`, lookahead `L`) → 10 dilated causal depthwise-separable conv layers
(dilation 1 … 512, state = their context) → × label embedding
(`Linear(label_len, 512) → LN → ReLU → Linear(512, enc_dim) → LN → ReLU`) → causal transformer
decoder over chunks of 13 latent frames (context: the previous 13) → mask × encoder output →
transposed conv with overlap buffer → `tanh`. `Net.stream_sizes = (hop 416, context 32,
lookahead 32)` samples; `Net.stream_step(x, label, buffers)` consumes
`context + k·hop + lookahead` samples and returns `k·hop`; `init_buffers` gives the three state
buffers. `extraction/neural_model.py`: `ensure_pretrained` (download, SHA-256),
`adapt_label_layer` (41 → 7 inputs from `label_init`), `build_finetune_model`,
`parameter_groups` (backbone / label), `save_checkpoint` / `load_checkpoint`
(`{version, model, labels, state, extra}`, `weights_only`).

**`NeuralTSEExtractor(Extractor)`** (`extraction/neural_tse.py`, 1 channel): `dry` FIFO
(latency) ‖ `StreamingResampler` session → model rate → input FIFO → every `block_chunks`
whole steps one `NeuralCore.step` (lock, `inference_mode`) → `StreamingResampler` back →
estimate FIFO primed with zeros. `y = dry + w · (1 − g) · (est − dry)`, `g = 10^(−dB/20)`, `w` =
0 … 1 fade (`ramp_ms`) between pass-through (empty labels: model not run, state reset) and
extraction. `latency_samples = ceil((lookahead + block − 1) · sr / model_sr) + filter delay`
(48 kHz: 487 + 22 = 509). `on_target_change`: `keep` | `reset` the model state. `start()` =
warm-up on the audio thread; with `live.compile` it first traces the step for calls of
`block_chunks … block_chunks + 2` steps (`NeuralCore.compile_steps`: `torch.jit.trace` +
`freeze`, checked against the plain step, run under `torch.jit.optimized_execution(False)`;
other step counts run untraced). `NeuralCore` is cached per `(checkpoint, mtime, device)`;
`extract_whole` = the same maths over a whole signal without streaming (evaluation).
`dsp/resample.StreamingResampler(source_rate, target_rate, channels, taps)`:
`y[m] = Σ_j h[(m·down) mod up + j·up] · x[(m·down) div up − j]`, `ceil(n·up/down)` outputs after
`n` inputs, delay `(taps − 1) / (2·down)` output samples; `taps_for_whole_delay` picks the second
filter's length.

**Method selection** (`extraction/offline.py`): `resolve_method(config, requested)` →
`(method, warning)`: `neural_tse` without a checkpoint file → `mask_baseline` + warning;
`build_extractor(config, activity, method=)` builds exactly that method; `engine/factory.
build_chain(..., method=)` adds the `extraction_fallback` warning (also when the checkpoint
cannot be loaded) and `gating_unavailable` only for the baseline. The neural extractor is
built before the detector: `factory.detector_device` returns `"cpu"` for the detector when
the extractor's core is on CUDA, `live.detector_on_cpu` is true and `detection.live.device`
is `auto` (one model per GPU in a live session). `Processor.start()` /
`ProcessorChain.start()`: called by the session worker on the audio thread before the first
chunk. Run sidecars store `method`, `parameters` (neural: checkpoint path + modification time,
model config, `block_chunks`) and `activity_mode` (`none` for neural).

**Training data** (`data/cache.py`, `data/reverb.py`): `soundspy data cache --task extraction`
renders every recipe once at the model rate into
`<processed>/cache/extraction_<rate>/<split>/shard_NNN.npy` (`(n, 2, samples)` float16: mixture,
target) + `shard_NNN.meta.npz` (`target_hot`, `present_hot`, `empty`, `reverb`, `target_start`,
`target_end`) + `index.json` (signature, `shards_done`). Shards are written as `.part` and
renamed; reruns render only missing shards; another signature is refused without `--force`;
free space is checked first. `recipe_rirs(recipe_id, n_events, rate, cfg, seed)`: with
probability `reverb.prob` a shoebox room (`sample_room`) and one unit-energy RIR per event
(`simulate_rirs`, pyroomacoustics); `mixtures.render(..., rirs=)` convolves each event before
summing, so `mixture == target + rest` holds and the target is reverberant.
`ExtractionCache.pair(i)` → memory-mapped `(2, samples)` view.

**Training** (`training/extraction_data.py`, `training/train_extraction.py`): crops of
`train_crop_s` addressed by `(index, epoch)` (placed on the target's stretch with probability
`crop_target_prob`), gain and noise augmentation, `RotatingSampler` (`epoch_recipes` crops per
epoch, every recipe once per `train_recipes / epoch_recipes` epochs). Loss per example:
`−(snr_weight · SNR + si_snr_weight · SI-SNR)` if the target sounds, else
`empty_weight · max(10·log10(|est|² / |mix|²), empty_floor_db)`. AdamW (two learning rates),
warm-up + cosine per update, AMP, gradient clipping, batch size found by measuring peak memory,
accumulation to `effective_batch_size`. Validation on fixed whole examples, on the system output
at the evaluation attenuation; `best.pt` by SI-SDRi; early stopping; `--resume` from `last.pt`.
Result (`experiments/tse_waveformer_v1`): best epoch 16 of 26, val SI-SDRi +3.72 dB; test
+3.28 dB (streaming = offline), +2.92 dB on the reverberant copy.

**Evaluation** (`training/evaluate_extraction.py`, `--method neural_tse`): the five step-06
systems + `neural_offline` (`extract_whole`), `neural_stream` (the live extractor in 20 ms
chunks) and `neural_live_db` (the stream output re-mixed to the live attenuation), on the same
recipes; breakdowns as in step 06 plus one / several target classes; a second pass on the
**reverberant copy** of the same recipes (rooms from `evaluation.reverb_seed`). Outputs in
`experiments/ext_neural_tse/` and `outputs/eval/ext_neural_tse/`.

## Neural extraction v2 (step 07b)

**Output gate** (`extraction/gate.py`, `gate` in `neural_tse.yaml`): `OutputGate(cfg, model_rate,
block=hop)` works per model step on the estimate `y` and the model input `x` of the same samples:
block mean squares → one-pole envelopes (rise `attack_ms`, fall `release_ms`) → `r = L_y − L_x`
(dB) → wanted gain `0` (`r ≥ open_db`) … `−depth_db` (`r ≤ close_db`), linear in dB → the gain
follows upwards with the attack coefficient, downwards with the release coefficient after
`hold_ms` without a reason to close → linear ramp inside the block. In `NeuralTSEExtractor` it
sits between the model and the up-resampler (no latency); reset with the model state.
`whole_estimates(core, x, sr, labels, gates)` runs the model once and returns the ungated
estimate plus one per gate setting (same filters as streaming); `extract_whole(…, gate)` and
`residual_mix` build the evaluation's whole-file outputs. `build_neural_extractor(config,
gate=None|bool)`, `build_extractor(..., gate=)`, `build_chain(..., gate=)`,
`SessionManager.set_gate`, `start_run(..., gate=)`; run sidecars' `parameters` hold
`model_name` and the full `gate` settings.

**Speaker queue draining** (`io/speaker_sink.py`): after each `write`, if the queue has been
longer than `prebuffer_chunks + 1` for `output.drain_after_s` (1 s), the oldest chunks are
dropped down to `prebuffer_chunks`, the first kept chunk's first `drain_fade_ms` (5 ms) are
crossfaded from the chunk that would have played, and `drained` / `drained_chunks` count it.

**Loss** (`training/extraction_data.py`): `quality_sum / B + leak_weight · Σ_silent-frames
(max(10·log10(E_out/E_mix), leak_floor_db) − leak_floor_db) / (B · F)`, frames of
`leak_frame_ms`, a frame is silent when the target's mean square is below `leak_silence_dbfs`;
quality as in step 07 for examples whose target sounds. Validation adds `leak_frames_db` (the
same frame measure over the silent frames of examples with a target, floor −60) and
`val_empty_examples` target-absent examples; the start model is validated as epoch 0;
`require_leak_not_worse`: an epoch becomes `best.pt` only if its target-absent leak is ≤ the
start's + 0.25 dB; `time_budget_h` (or `--time-budget-h`) stops before an epoch that would not
fit; resumed time is counted.

**Data.** LibriSpeech (`data/collectors/librispeech.py`, alias `librispeech://` →
`<external>/librispeech/LibriSpeech`; `fg:<datasets.librispeech.class>`, split = official
subset from `splits.librispeech`, group = speaker; not counted in the FSD50K validation
rebalance). `data/clip_cache.py`: `soundspy data cache --task clips` writes
`<processed>/cache/clips_<rate>/<dataset>/<path>.wav` (PCM_16, mono) for
`neural_tse.data.clip_cache` datasets/splits; `ClipLibrary.load_segment` reads such a copy when
it exists for the wanted rate. Room bank (`data/reverb.py`): `soundspy data cache --task rirs`
→ `rir_bank_<rate>.npz` (offsets, room facts, signature) + `.npy` (float16 responses, tails cut
at `trim_db`); `RirBank.draw(rng, n)` = one room, distinct positions. Recipe sampling
(`data/mixtures.py`): `RecipeSampler(library, labels, mix, split).sample(rng, id, spec)` is the
only sampler (`generate_recipes` = a seeded loop over it; the frozen files are reproduced
exactly); `MixtureConfig` adds `partial_target_prob` / `partial_switch` (`Recipe.switch_s`),
`hard_negative_prob` / `hard_negative_pairs`, `source_mix` and `lowpass_prob` / `lowpass_hz`;
`DataConfig.dynamic` = `mixtures` + `mixtures.dynamic`. `render(..., lowpass_hz=)` filters
events before levelling; `meta["class_energy"]`. `data/dynamic.py: DynamicMixer.example(epoch,
index)` (seeded by `(seed, epoch, index)`; crop around a random active target moment, or around
the switch of a partial target); `training/datasets.py: DynamicExtractionSet`.

**Evaluation** (`--name`, `--no-reverb`, `--no-benchmarks`): extra systems `neural_v1`
(`evaluation.compare_checkpoint`, whole file), `neural_nogate`, `neural_high_db`
(`evaluation.high_attenuation_db`); `worse` (count of SI-SDRi < −5 dB) and `dominant` (loudest
non-selected class, from `class_energy`) per recipe; benchmark sets `absent`, `pair_absent`,
`pair_a`, `pair_b`, `librispeech` (`evaluation.benchmarks`), frozen in
`<mixtures>/bench_<name>.jsonl` (first line = the settings). `soundspy evaluate gate`
(`training/tune_gate.py`): the model once over the validation set, a grid of gate settings,
SI-SDRi / worse / suppression at 30 and 40 dB, `gate_tuning.json|md` next to the checkpoint.

Result: `experiments/tse_waveformer_v2` (`leak_floor_db` −50) stopped at epoch 15, val +2.32 dB;
`experiments/tse_waveformer_v2b` (`leak_floor_db` −30, the configured checkpoint) best epoch 20 of
30, val SI-SDRi +3.17 dB, target-absent leak −17.8 dB (v1 +3.72 / −14.1). Gate −12 / −18 / 15 dB
(tuned on val, cost 0.30 dB). Test (`experiments/ext_neural_tse_v2/`): +2.51 dB with the gate,
+2.88 without, suppression −17.1 / −15.6 dB (v1 +3.28 / −12.5; v1 + gate,
`experiments/ext_neural_tse_v1_gate/`: +2.97 / −14.0); streaming = offline.

## Hybrid extraction (step 07c)

Method `hybrid` (default, `configs/extraction/hybrid.yaml`): `HybridExtractor`
(`extraction/hybrid.py`) with routes `off` (the input), `speech_enhancer` (exactly
`speech.labels` selected: DeepFilterNet3), `waveformer` (anything else, including speech + other
classes: `WaveformerStream`), optionally `cascade` (`speech.route: cascade`: Waveformer, then
DeepFilterNet3). Every route's estimate is delayed to the slowest route's latency (FIFO pads), so
the extractor has one fixed `latency_samples` (1919 at 48 kHz). A selection change starts the
new route's network at once; its weight ramps up (`live.ramp_ms`) only one latency later (its
estimate is valid from then), the old one ramps down and rests afterwards. Resting routes are
not called at all; a route that starts again is `reset()` and its pad re-primed (saves ~1 ms
per chunk on the live Waveformer route). `y = G · (est + g · (x − est))`, `G` from
the gate. `build_hybrid_extractor(config, activity, device=, gate=)` notes a missing route
(`notes`, warning `hybrid_route_unavailable`); neither route → `HybridUnavailable` →
`resolve_method` / `build_chain` fall back to `mask_baseline` with `extraction_fallback`.
`detector_device` looks at `HybridExtractor.core` (the Waveformer's). `start()` pins the audio
thread to the performance cores (`engine/cpu.py`, `GetSystemCpuSetInformation` →
`SetThreadAffinityMask`; no-op on single-class CPUs and off Windows).

**`WaveformerStream`** (`extraction/neural_tse.py`): the resampling bridge, model steps and
optional 07b output gate taken out of `NeuralTSEExtractor` (which now mixes on top of it);
`process(x, labels | None)`, `latency`, `start()`, `request_reset()`, `model_ms()`.

**Speech enhancer.** `extraction/models/deepfilternet/` (MIT / Apache-2.0, headers kept):
`dsp.py` = libDF's STFT (Vorbis window 960, hop 480, `wnorm = 2·hop/fft²`, unnormalised inverse),
ERB widths (`erb_fb`), ERB dB features with running mean (init −60…−90 dB) / 40, unit-normalised
96 complex bins (init 0.001…0.0001), `alpha = 0.99`; `model.py` = DfNet3 with the checkpoint's
module names, `forward` (whole sequence, as upstream) and `stream(spec, erb, low, state)` with
state = (2 feature frames ×2, 4 spectra, 4 c0 frames, 3 GRU states); the first
`conv_lookahead` frames of a stream only enter the spectrum window (`push_spectra`), resting
frames move the windows and clear the recurrent state (`push_features`); `deep_filter_real`
(no complex tensors, ONNX-exportable); `fuse_for_inference` replaces depthwise 1×1 convolutions
by `ChannelScale` (PyTorch ran them as 64 calls each on one CPU thread). `speech_model.py`:
`ensure_weights` (zip + SHA-256 from `hybrid.yaml`, unpacked to
`<model_cache>/deepfilternet/DeepFilterNet3/`), `read_params(config.ini)`, `load_model` (strict,
`weights_only`), `export_onnx` (opset 17, dynamic frame count, cached next to the model as
`DeepFilterNet3_stream_v<EXPORT_VERSION>_<sha12>.onnx`). `speech_enhancer.py`: `SpeechCore`
(backend `onnx`: ONNX Runtime CPU session, NumPy state, checked against PyTorch within 1e-4 at
load; `torch`: any device; `whole()` always PyTorch), `SpeechEnhancer.process(x, active)`
(latency `(hop − 1) + conv_lookahead·hop + (fft − hop)` = 1919), `enhance_whole`,
`load_speech_core` (cached). `soundspy data download deepfilternet` downloads, unpacks and
exports.

**`HybridGate`** (`extraction/hybrid_gate.py`, `gate` in `hybrid.yaml`): blocks of `block_ms`
counted from the stream start; per completed block: one-pole envelopes of est and input
(`attack_ms` / `release_ms`) → `ratio_db`; *rise* = ratio > `reopen_ratio_db` and input above
`min_level_dbfs` and no warm-up left; presence from the `ActivitySource` every 10 blocks
(`active`, and `absent(labels, centre, now, close_prob_factor)`: every selected class's smoothed
probability below factor × its threshold); close when confidently absent for `close_hold_ms` and
no rise for `close_hold_ms`, ramp `close_ms`; otherwise open, ramp `open_ms`; the next block
ramps linearly (in dB) to the new position; closed gain `10^(−attenuation_db/20)`.
`restart(warmup)` after a speech-enhancer route starts: rises ignored for `warmup_ms`;
`start_closed` (with an activity source) starts a stream closed. `ActivitySource.absent`
(default: not active); `LiveDetectorActivity(state, lag_s, thresholds)` (the factory passes the
detector core's thresholds); `TimelineActivity(..., probabilities=, thresholds=)` (both timeline
builders store their smoothed probabilities). Offline (`extract_buffer`) uses the centred
timeline; without a detector the gate stays open (note in the run info).

**API / UI.** `/api/config`: `hybrid` in `extraction_methods`, `default_gates` per method;
`default_gate` = the default method's. `SessionManager.selected_gate` = the chosen method's own
default unless switched; choosing another method resets the switch to that method's default.
Status `extraction`: `route`, `routes`, `gate_state` (open | closed | off), `gate_closed`,
`gate_reopened`, `speech_enhancer` / `waveformer` (model, device, latency_ms, model_ms(_p95)),
`performance_cores`, `notes`. Frontend: "Hybrid" in the selector, the Gate switch for Hybrid
and Neural, session bar `Hybrid · speech enhancer · cpu (onnx) · gate closed · +39.98 ms`.

**Evaluation** (`training/evaluate_hybrid.py`, `--method hybrid`): systems `wf`, `wf_hgate`,
`dfn`, `dfn_hgate`, `cascade`, `cascade_hgate` (Speech-only selections have the last four),
`hybrid_offline` / `hybrid_live` (centred / causal timeline), `hybrid_stream` (20 ms chunks
through `HybridExtractor`, main set only), `hybrid_live_db`, `hybrid_high_db`; whole-file
outputs via `gate_output` (the same gate over `latency` zeros + the signal); per-recipe
`interrupt` (`metrics.interruption_rate`); `speech_only` summary. `summarize` / CSV accept
systems missing for some recipes. `soundspy evaluate hybrid-gate`: the configured route once
over `--n` val recipes + `--bench-n` val copies of the pair benchmarks
(`<mixtures>/bench_val_<name>.jsonl`, `benchmark_sets(split=, counts=)`), every combination of
`tuning`, live (causal) timeline; `experiments/ext_hybrid/gate_tuning.json|md`.
Real-room benchmark: `soundspy record-benchmark` → `data/benchmark/<session>/<part>_NN.wav`
(sidecar `benchmark_session`, `part`); `training/real_benchmark.py` (`build_cases`,
`score_case`, `model_systems`, `evaluate_real`) → `experiments/ext_hybrid/real_room.json|md`.

Result (`experiments/ext_hybrid/`): gate 400 ms / 0.5 / −6 dB, warm-up 1 s (val), speech input gain +10 dB (`SpeechEnhancer(input_gain_db=)`, `enhance_whole(input_gain_db=)`, `HybridCores.speech_gain_db`). Test +3.20 dB offline = streaming, +2.06 with the live detector (v1 +3.28); music only with Speech selected −45.2 dB at 30 dB, −56.0 at 40 dB; speech over music +7.0 offline / +4.0 live (v1 +5.33); real room at 0 dB +12.0 / +11.8 (classical), +10.7 (pop), speech-only interruption 0.2 %; owner's classical recording −25.4 dB (the first 2 s of the stream). Live: Speech route RTF p95 0.39, Waveformer route 0.72 (worst 0.86, as Neural alone), 144 ms.

## Speech-route gate (step 07d)

**`SpeechRouteGate`** (`extraction/speech_gate.py`, `speech_gate` in `hybrid.yaml`): the speech
route's gate. Per `block_ms` block (counted from `origin`, the stream sample at which the gate was
(re)started): one-pole envelopes of DeepFilterNet3's estimate (input gain undone) and its input
(`ratio_attack_ms` / `ratio_release_ms`), `r` = their ratio. State OPEN / CLOSED: OPEN → CLOSED
when `r < close_db` (or input below `min_level_dbfs`) for `hold` blocks without a break, CLOSED →
OPEN when `r > open_db` and the input above `min_level_dbfs` (`open_db > close_db`, checked by the
loader); `hold` = `close_hold_confident_ms` when the `ActivitySource` says `absent(…,
close_prob_factor)`, `max(close_hold_ms, detector_override_max_ms)` when it says `active`,
`close_hold_ms` otherwise (asked at most every 10 blocks, and only once `r` has been low for the
shortest hold). Position ramps `open_ms` / `close_ms`, the next block ramps linearly in dB as in
`HybridGate`; `positions()` / `gains()`; `position_gains(pos, attenuation_db)`. `reset()` = a
stream (closed when `start_closed`, no warm-up); `restart(at_sample, warmup)` = the speech route
(re)starts mid-stream: closed again, `r` unused for `warmup_ms`, detector times offset by
`at_sample`. Nothing selected or disabled: open at once.

**In `HybridExtractor`**: `speech_gate` exists when a speech route does; it is fed the speech
route's own padded estimate whenever that route runs (`restart(self._pos)` when it starts again
after resting) and its gains replace the `HybridGate`'s while the incoming route is a speech
route. The `HybridGate` runs on every chunk as in 07c (Waveformer route, pass-through). `gate=`
switches both. Status `extraction.gate_kind`: `speech_route` | `detector`; `gate_state`,
`gate_closed`, `gate_reopened` are the gate in use (`active_gate`).

**Evaluation.** `evaluate_hybrid.speech_gate_positions` / `speech_gate_output` /
`mix_with_positions` (whole file, `latency` zeros first, as streaming); `configured_output(config,
route, …)` = the speech-route gate for `dfn` / `cascade`, the hybrid gate for `wf`; new system
`dfn_sgate`; the `hybrid_*` systems use `configured_output`. `real_benchmark`: `find_pauses`
(50 ms frames ≤ room level + 6 dB between two speech frames; room level = the `room` take's
median frame level), `pause_energies` → summary `pause_{brief,short,long}_db` (energies pooled
over the group's pauses: < 0.5 s, 0.5–2 s, ≥ 2 s), `music_start` cases (every 6 s of each music
take, 5 s long; `leak_s` = 20 ms frames with the output less than 30 dB below the input) and
`speech_start` cases (0.2 s before up to 8 words after ≥ 0.5 s pauses; interruption rate); systems
`hgate_offline` / `hgate_live` (the speech route with the 07c gate); summary groups per ratio,
`mixes`, per music; `evaluate_real(name=, role=)` → `experiments/<name>/real_room.json` +
`real_room_<session>.md`, listening files `outputs/eval/<name>/real/<session>/`.
`training/evaluate_speech_gate.py`: `soundspy evaluate speech-gate --session <tuning>` (Speech-alone
val recipes among `--n` + val `pair_a` / `pair_absent` / `librispeech`, `--bench-n` each, and the
tuning session's cases; DeepFilterNet3 once, both timelines; rows `none`, `07c`, the
`speech_tuning` grid with `open_db > close_db`; rule in its docstring; then `warmup_ms` ∈
{0, 100, 200, 300, 500, 1000}) → `experiments/ext_hybrid_07d/speech_gate_tuning.json|md`;
`--check`: the test set's Speech-selected sets → `synthetic_test.json|md`.
`record-benchmark`: the room part prints `room_tone_note` instead of the "very quiet" warning
(`level_warnings(quiet_expected=True)` warns only below `DEAD_INPUT_DBFS` = −90).
`find_sessions(root, "A+B")` / `load_takes(folders, max_seconds)` (several sessions scored together, take names prefixed with the session's last four characters; every take cut at `max_seconds`); `room_for(room, n)` repeats a shorter room take; pause energies are pooled unrounded.

Result (`experiments/ext_hybrid_07d/`): tuned −12 dB / 100 ms / −9 dB, warm-up 0, detector hold 1000 ms. Held-out real room (`20261119-164017-bb5e+20261119-164508-2d33`, 56 s, live, 40 dB), classical: short pauses −33.0 dB (07c −30.5), long −42.5 dB (07c −38.5); song with vocals ~−15 dB for every system; speech cut 0.3 %; 0 dB speech over music −0.15 / +0.27 dB vs 07c; stream start 0.0 s. Synthetic test live +0.14 to +1.23 dB, music only −42.8 dB (07c −46.1), offline 0.5–2.1 dB below 07c. Live: speech route RTF p95 0.34 (worst 0.45), Waveformer route 0.66 (worst 0.74), 0 underruns.

## Step 08: Tab 1 finished

**Per-route delay** (`extraction/hybrid.py`): `_effective[route]` = the route's own latency
(`fixed_latency`: every route the slowest's); `_DelayLine` holds the dry mono input once and
`read(delay)` serves each route's dry at its delay (residual mix, `aligned_dry` for Bypass via
`ProcessorChain`, which uses the stage's `aligned_dry` when it is the single stage after the dry
tap); `latency_samples` = the incoming route's delay (status, estimate); `max_latency_samples`.
During a route change the 20 ms crossfade mixes each route's output at its own delay. The
`HybridGate` gets the Waveformer's latency, the `SpeechRouteGate` the speech route's.

**Stream options** (`config.py`, `default.yaml`): `capture.latency` / `output.latency` (None =
PortAudio's default \| `low` \| `high` \| seconds), `capture.exclusive` / `output.exclusive`
(`sd.WasapiSettings(exclusive=True)`), `output.stall_timeout_s` (2.0): `SpeakerSink.write()`
raises `OutputLostError` when the stream had called back and then stayed silent that long.
`MicSource`'s stall message names unplugging and Restart.

**Preloading** (`engine/preload.py`): `ModelPreloader(config, method)` plans the steps of the
configured method (Waveformer via `neural_tse` caches, DeepFilterNet3 `SpeechCore`, detector on
`detector_device`), runs them on a daemon thread (`start()`), each warmed; `wait(progress,
stopping, timeout)`; `status()`. Started in the lifespan when `api.preload_models`;
`SessionManager.preloader`. `engine/resources.py`: `process_memory_mb` (Win32
`GetProcessMemoryInfo`), `gpu_memory_mb`.

**Tools.** `engine/live.py`: `live_session(config, …)` = the session the API would build, without
the API (refreshes devices first). `io/loopback.py`: `click_train` (−6 dBFS, 1 s apart),
`find_arrivals` (matched filter scaled by the click's energy, floor = its median, `min_snr` 8 =
18 dB, onset = earliest ≥ ½ peak within 3 ms before it, window capped at the next click; the app's
copy matched against the recorded direct arrival (`segment_ms` 10 from 1 ms before), searched
from max(`min_gap_s`, d/2); `Arrivals.coupling_db` = worst third-octave band of the averaged
direct arrivals (30 ms) over the click, lead-in noise subtracted), `app_gain_db` (loop
`LOOP_DB` −10, clamp −20…+20), `app_delays`, `play_and_record` (one `sd.Stream`);
`cli/measure_latency_cmd.py` (hardware alone, `--through-app [--method --labels]`, `--all`;
Bypass on, playback gain from the hardware run's coupling; `diagnosis()`;
`experiments/realtime/latency_<time>.json` + `latency_latest.json`, recordings
`outputs/latency/<time>/<mode>.wav`).
`cli/soak_cmd.py`: per-minute samples (underruns, dropped, drained, RTF p95, delay, RAM, VRAM),
`--set` via `config.override(config, "a.b", value)`; `experiments/realtime/soak_<time>.json`.
`cli/report_cmd.py` + `report.py`: `Results` (every stored result file), sections, `figures()`,
`build()`, `rerun()`. `cli/app_cmd.py`, `start.ps1`. `cli/serve_cmd.log_config(config)`: rotating
file handler `data/logs/soundspy.log` (1 MB × 5) for uvicorn's and `soundspy.*` loggers.
`user_settings.py`: `load/save/apply_user_settings`, `KEYS = ("output_device",)`.

**Frontend.** `SemanticTab`: session bar + areas Listen / Sounds / Visuals + `<details>`
recordings. `SessionBar`: warming text, Restart on error, summary (method · route,
`GateIndicator`, `latencyLabel` = measured if `/api/latency` has the route's mode, else estimated),
Details. `ExtractionControls`: `METHOD_INFO` labels + help. `OutputDeviceControls`. Hooks
`useKeyboardShortcuts` (Space = Bypass, M = Mute; ignored when an input, select, textarea, button
or summary has the focus), `usePersistedSettings` + `store/persist.ts` (`soundspy.semantic.v1`:
selected, attenuation, method, gate, spectrogram; validated; every access in try/catch).

**Measured** (laptop): Waveformer route 94.6 ms estimated (was 134), speech route 134 ms; soak
with MMCSS: speech 30 min / Waveformer 10 min, 0 underruns / dropped / drained, RTF p95 worst
0.37 / 0.61, RAM 1.25 → 1.19 GB, VRAM 58 MB; start-up: server 4.1 s, models 11.3 s, first
session 0.9 s.

## Voice assistant: speech input (step 09)

```
MicSource / FileSource ─► ChannelReducer(mean) ─► HybridExtractor, speech route only ─► (no speaker)
   (48 kHz)                                        DeepFilterNet3 (assistant.gate: false)
                                │ chain.dry (the same samples, unprocessed)      │ enhanced
                                └──────────────► UtteranceRecorder ◄─────────────┘   audio thread
ptt_start / ptt_stop (WS, REST) ──────────────►     │ Utterance(enhanced, raw)
                                                    ▼
                      JobWorker ("soundspy-asr", a queue) ─► WhisperTranscriber (16 kHz)
                                    ─► reject_reason ─► SessionStore ─► TranscriptEvent
```

- **Modes** (`engine/modes.py`): `SEMANTIC`, `ASSISTANT`. `build_assistant_chain` (factory): reducer →
  the Hybrid's speech route (`build_speech_extractor`; always on, so DeepFilterNet3 is warm) with
  `TargetSpec(speech labels, assistant.attenuation_db)`, **without the speech-route gate**
  (`assistant.gate: false`, chosen on dev-clean); side: `Analyzer` (levels only); `post_side`:
  `UtteranceRecorder`, whose `raw` callable is the chain's delay-matched dry signal. No detector, no
  Waveformer, no `SpeakerSink`.
- **`UtteranceRecorder`** (`assistant/utterance.py`): `press()` / `release()` from any thread, applied at
  the next chunk; ring buffer of `preroll_ms` (300), `postroll_ms` (300), `max_utterance_s` (30, then
  `end = "max_length"`); pressing again in the post-roll ends that utterance first.
- **`AssistantSession`** (`assistant/session.py`): owns recorder, worker, store. `ptt_start/stop`, `ask`,
  `set_enhancement`, `status()`; state `listening` → `transcribing` → `idle`. `released_at` starts the
  latency clock (`asr.latency_s` = release → text, post-roll included).
- **Storage** (`assistant/store.py`, rule 19): `data/assistant/<YYYYmmdd-HHMMSS-xxxx>/` with
  `session.json`, append-only `turns.jsonl` (the last line of an id wins) and
  `turn_NNN_{enhanced,raw}.wav` (float32; `assistant.keep_audio`). Created at the first turn. DB
  index: `assistant_sessions`.
- Turn (step 10 adds `answer`, next section): `{id, session_id, index, created, input: speech|text, text, rejected: null|empty|no_speech|
  noise_phrase|repeated, error, audio: {enhanced, raw}, enhanced: bool, utterance: {duration_s, preroll_s, end},
  asr: {model, device, elapsed_s, wait_s, latency_s, avg_logprob, no_speech_prob, segments…}}`.
- **`asr/`**: `Transcriber.transcribe(AudioBuffer) -> Transcript`; `WhisperTranscriber`
  (faster-whisper 1.2.1 / CTranslate2; `device: auto` = CUDA if it works, else CPU;
  `int8_float16` / `int8`; `preload_cublas()` loads `torch/lib/cublas64_12.dll`, because the
  CTranslate2 wheel does not ship it); `asr_available(config)` = missing files in words; pinned
  revisions + SHA-256 in `configs/asr/default.yaml`, weights in `<model_cache>/whisper/<model>`.
- **Residency** (`engine/preload.py`, `ModelResidency`): one mode's models in memory. `switch(mode)`
  frees the other mode's shared caches (`release_models`: Waveformer, detector / Whisper;
  `gc.collect`, `forget_traces()` = clear TorchScript's global registry, which otherwise keeps
  every traced Waveformer step's weights on the card, `torch.cuda.empty_cache`); DeepFilterNet3 (CPU) belongs to both.
  `resources.py` reports the card's total use through NVML (`card_used_mb`), since CTranslate2's
  memory is invisible to PyTorch. Offline runs on the page use the CPU while the assistant is open.
- **Evaluation**: `training/evaluate_asr.py` (dev-clean choices with rules fixed in the module
  docstring, test-clean results), `training/real_asr.py` (`data/benchmark_asr/`; odd prompts tuning,
  even prompts held-out), `asr/wer.py` (Levenshtein on words after Whisper's English normaliser).
- **Counting (step 10):** units written out = symbols (`UNITS`), 2–3 neighbouring words = one
  compound; `strict=True` = step 09's counting; `soundspy evaluate asr --rescore` recounts the stored
  transcripts (`experiments/asr/rescoring.md`).
- **Principles for steps 10–13:** local models only (web search is the only network use); English;
  push-to-talk; the assistant never runs commands or changes anything on the computer.

## Voice assistant: the language model (step 10)

```
 accepted question (ASR thread) ─► _AnswerJob ─► JobWorker ("soundspy-llm") ─► Agent.answer(...)
                                                                                  │ Conversation.prompt
 AnswerStart / Delta / Done / Error events ◄── pieces (≤ 20/s) ◄── OllamaStream ◄─┤   (fits num_ctx)
 turns.jsonl: the turn again, with `answer` (last line of an id wins)             │
 CancelToken.cancel(): ptt_start, ask, cancel, new_conversation, close ──────────►│
                                          ToolRegistry (next section) ◄───────────┘ ≤ max_tool_rounds
```

- **`llm/`** (library; standard library HTTP only): `base.py` (`LLMClient`, `ChatStream.cancel()`,
  `Message`, `ToolCall`, `TextDelta`, `ChatDone`, `LLMError(code, message)`), `ollama.py`
  (`OllamaClient`: chat, version, installed, loaded, load, unload, pull, create), `models.py`
  (`ensure_model`, `load_model`, `unload_model`, `status`, `advice`).
- **Config** `configs/llm/default.yaml` (+ `system_prompt.md`, `eval.yaml`): host (an address of this
  computer only; names ending in `cloud` refused), `model`, `num_ctx`, `num_gpu`, sampling, limits,
  time limits, `models` (name in Ollama, library tag, SHA-256 of the weights, `text_only`, `thinking`,
  licence, the makers' sampling options). `AppConfig.llm` = None: no answers (tests).
- **Text only.** `text_only` models get a second name in Ollama made of the same weight blob without
  the vision projector; `num_gpu: 99` puts every layer on the card. Ollama's own split kept a third of
  the same model on the CPU (27 instead of 54 tokens/s) although all of it fits.
- **Timeouts:** connect 1 s, first byte `load_timeout_s`, then `request_timeout_s` per gap. Ollama
  sends no header before the first word; on Windows `shutdown()` does not wake a waiting `recv`, so
  the client polls (50 ms) for cancellation until the first byte.
- **`Conversation`** (`assistant/memory.py`): instructions + remembered turns + question must fit
  `num_ctx − max_answer_tokens`; lengths estimated (`CHARS_PER_TOKEN`); oldest turns dropped down to
  `LOW_WATER`, so that the beginning (Ollama's prompt cache) changes rarely. Failed answers are not
  remembered, stopped ones with what was written.
- **`Agent`** (`assistant/agent.py`): knows no threads or sessions; `answer(conversation, question,
  on_text, cancel) -> Answer`. Tool calls are checked against their JSON Schema and executed
  (`ToolRegistry.execute` never raises: the model reads the problem); the last round offers no tools.
- **The newest input wins** (`AssistantSession`): `ptt_start` and `ask` cancel the open answer; a question
  overtaken by the next one while it was being transcribed is stored and marked interrupted.
- `answer`: `{text, model, state: done|interrupted|error, interrupted, error, timings: {first_token_s,
  total_s, tokens_per_s, load_s, question_to_first_token_s, question_to_done_s}, tokens: {prompt, answer},
  cut_off, tool_calls[], memory: {remembered, dropped}}`; `question_to_…` count from letting go.
- **Residency:** the language model is the last step of the assistant's plan (with a warm-up that
  fills the prompt cache with the instructions) and the first thing `release_models` frees (`keep_alive:
  0`, then waits until `/api/ps` no longer lists it). `ModelResidency.close()` frees it when the app
  stops.
- **Evaluation:** `training/evaluate_llm.py` (rules in the docstring), `experiments/llm/`
  (`metrics.json`, `metrics.md`, `answers.json`), the blind review in `outputs/eval/llm/`.
- **Page:** `AnswerView`, `Markdown` (react-markdown + remark-gfm: no raw HTML, no images loaded,
  safe link addresses), `CodeBlock`; `appStore.liveAnswer` holds the one answer being written.

## Voice assistant: tools (step 11)

```
 question ─► Router (router.yaml; the user's auto | on | off) ─┬─ rule: this computer ─► get_system_info ─┐
                                                               ├─ rule / user: web ─► query (LLM) ─► web_search
                                                               └─ no rule: the model decides, both offered │
                                                                                                           ▼
 answer ◄─ citations.check (numbers, unfounded figures) ◄─ LLM ◄─ instructions + turns + question + results
```

- **`assistant/tools/base.py`:** `Tool` (`name`, `description`, `parameters` = JSON Schema, `read_only`, `timeout_s`,
  `run(args, ToolContext) -> ToolResult`, `prepare()`), `ToolResult` (`content` for the model, `display`, `sources`, `error`,
  `details`, `shareable`, `devices`, `untrusted`), `Step`, `Source`, `ToolRegistry` (refuses a tool without `read_only is
  True`; `execute` never raises and ends after `timeout_s` or when the answer is cancelled; thread `soundspy-tool`).
- **Read-only (rule 21)** is checked by `tests/assistant/test_tools_guard.py` on the source code of the package: no process,
  no `ctypes`, no file writes (only `cache.py`), only the reading functions of NVML / psutil / winreg.
- **`get_system_info`** (`system_info.py`): categories `gpu cpu memory disks os battery network audio soundspy software all`;
  2 s cache. Never in a result: IP / MAC addresses, network, computer, account and volume names, serial numbers.
- **`web_search`** (`web.py`): `clean_query` → cache → `SearchProvider` (`providers.py`: `Firecrawl` without a key, `Wikipedia`)
  → `WebClient` (`fetch.py`: public addresses only, pinned to the looked-up address, size / time / type limits) → `reading.py`
  (trafilatura, neutralised, 120-token chunks, BM25, ≤ 1,500 tokens) → `<source id site title page_updated>` blocks.
  A refusal pauses a provider (`Retry-After` or `refusal_pause_min`), the next one is asked, the step's text says why.
- **Page text is data (rule 23).** `untrusted` results close the tools for the rest of the answer (`_Run.closed`): the program runs
  none, whoever asks. The tools' descriptions stay in the prompt (otherwise Ollama reads the whole prompt again). Only question
  and answer are remembered.
- **Privacy (rule 24).** `PrivateData` belongs to the `Conversation`: names of the account and computer, what the user said
  about themselves, values and device names read by `get_system_info` except the `shareable` ones.
- **`Router`** (`router.py`): `Decision(by: user | rule | model, category, search, rule, encyclopedia, web)`; `then_search` rules read
  the computer first. Patterns only in `configs/assistant/router.yaml`.
- **`citations.py`** (changed in step 12): `CheckedText` goes over the answer while it is written, a sentence behind the model. A figure from 10 on
  that is in no passage and not in the question is replaced by `(the sources don't state this)` (`unfounded` lists them). Source numbers are
  brought into one form; if there are none, the program adds them (`citation_added`): behind the answer or as a last line `Sources: [1], [3]`.
- **Not covered (step 12).** `reading.coverage`: the share of what the question names (names and their numbers weigh most) that the chosen
  passages contain. Below `min_coverage` (0.5) the program begins the answer with `NOT_COVERED_TEXT` and the model is told so (`covered: false`).
  Pages from `post_sites` are marked as posts. Results of `get_system_info` are in the context of a web answer only when the same question planned both.
- **Limits (step 12).** `Retry-After`, 402, 429 → the next provider, step text `Web search limit reached; using Wikipedia: …`. Optional key:
  environment variable `firecrawl_key_env`, read per request, redacted from errors. `warm.py` + `soundspy assistant warm-cache`: results, pages and
  the model's search words of the demonstration's questions are cached for a day.
- `answer` additionally: `route: {by, rule, web, planned[], used[]}`, `search_query`, `sources[]: {number, title, url, domain,
  date, cited}`, `citations`, `unfounded[]`, `timings.stages: {system_s, query_s, search_s, read_s}`, `tool_calls[]: {name, arguments, ok,
  result, seconds, display, error, details}`.
- **Context:** `num_ctx` 8192 (+130 MB against 4096); `results_tokens()` is kept free for tool results.
- **Real time:** one page is extracted at a time, with a 1 ms thread switch interval (`reading._giving_way`) and Windows' fine timer
  while the session is open (`engine/cpu.fine_timer`), so that the audio worker keeps its turn.
- **Evaluation:** `training/evaluate_tools.py`, questions in `configs/assistant/{routing,system,search}_eval.yaml`, results in
  `experiments/tools/`.
- **Page:** `Steps`, `Sources`, `WebChoice`, `citations.ts` (remark plugin: `[n]` → the link of the source the *backend* sent).

## Voice assistant: spoken answers and transcripts (step 12)

```
 LLM ─► CheckedText ─┬─► answer_delta ─► page                      (thread soundspy-llm)
                     └─► Talk.add ─► SentenceStream ─► pieces
                                                         │  ≤ 12 s ahead
                  normalize.spoken ─► Phonemizer ─► Kokoro (ONNX, CPU) ─► 48 kHz     (thread soundspy-tts)
                                                         ▼
                                     SpeakerSink (own stream, opened with the session) ─► loudspeakers
 audio thread: UtteranceRecorder.deaf() = Speaker.audible ─► pre-roll without the assistant's voice
```

- **`Synthesizer`** (`tts/base.py`): `synthesize(text, voice, speed) -> AudioBuffer`, `cancel()` from any thread, `sample_rate`. One
  implementation, `KokoroSynthesizer`; `load_synthesizer(config)` keeps one in memory, the assistant's `release_models` frees it.
- **ONNX Runtime options matter:** memory arena **on**, memory pattern off, 4 threads, no spinning. Every sentence has a new length; without the arena
  each one takes 3 GB of fresh pages from Windows. `cpu.full_speed(True)` while the voice is loaded (no power throttling of a
  process without a window).
- **`SentenceStream`:** whole sentences as soon as the next begins, long ones cut at clauses; `first_chars` 40, then ≤ 1.8 times the piece
  before, at most `max_chars` 200, counted in **spoken** characters.
- **`Speaker`:** `begin` / `Talk.add` / `finish` / `stop`; the newest talk wins; a watcher thread (`soundspy-tts-watch`) turns the sink's position into
  `TtsEvent`s; the last 240 s of speech are kept for "Play". Failures end the speech with a message, never the answer.
- **Barge-in:** `ptt_start` → `Speaker.stop()` → `SpeakerSink.fade_out(8 ms)` empties the queue, `RunOptions.terminate` breaks off the computation.
- **Echo guard:** `audible` from the first queued sample until `guard_ms` (200) after the last one left the card. The recorder's pre-roll leaves
  these chunks out, and so does the recording itself while the guard lasts.
- The output stream is always opened with the assistant's session (PortAudio: only on the thread that initialised it) and plays silence until
  something is said.
- `answer` additionally: `spoken`, `speech: {voice, speed, state: done | stopped | error, pieces, late, first_piece_s, first_sentence_s, first_sound_s,
  synthesis_s, audio_s}` (seconds from the release of the button).
- **`transcript.py`:** `render(session, turns, first)` → Markdown; written completely after every finished turn (temporary file, `os.replace`); `transcript:
  {enabled, first}` in `session.json`. `turns.jsonl` stays the truth (rule 19).
- **`pdf.py`:** markdown-it-py (HTML off) → fpdf2 with embedded fonts; pictures are printed as links, nothing is fetched; on a layout error plain text.
- **Deleting** (`api/routes/assistant.py`): the only deletion in the assistant. The id must match the pattern of session names, the folder must be a direct
  child of `paths.assistant` and no link, and not the running session.
- **Second look (step 12, `asr/hints.py`):** `hotwords` are not given to every recognition (Whisper recites them for noise); only when a word of the
  result resembles one, the audio is recognised once more with them, and only the resembling words are taken over.

## Training data (step 04, `soundspy.data`)

Storage (`paths` in `default.yaml`; large data never inside the repository):

| key | default | content |
|---|---|---|
| `external` | `D:/SoundSpyData/external` | `<dataset>/` = extracted data + `archives/` + `SOURCE.json` + `.done` |
| `processed` | `D:/SoundSpyData/processed` | `clip_index.parquet` (+ `.csv`), `activity/<dataset>.npz` |
| `mixtures` | `D:/SoundSpyData/mixtures` | `<split>.jsonl` recipes |
| `model_cache` | `D:/SoundSpyData/models` | `TORCH_HOME`/`HF_HOME`/`XDG_CACHE_HOME` sub-folders (set at CLI/API start if unset) |
| `custom` | `data/custom` | `<class>/<class>_NNNN.wav` + sidecar (`class`, `session_id`) |

Path aliases (`data/aliases.py`): `esc50://` → `<external>/esc50/ESC-50-master`,
`fsd50k://` → `<external>/fsd50k`, `custom://` → `<custom>`, `librispeech://` →
`<external>/librispeech/LibriSpeech` (07b). The index stores only aliases.

Clip index columns: `clip_id, dataset, path, duration_s, sample_rate, channels, mids (list),
raw_labels (list), role, split, group, license`. `role` ∈ `fg:<class_key>` | `bg` | `excluded`.

Role rule (`data/roles.py`): `F(c)` = descendants of the class mids, `A(c)` = their ancestors.
`M'` = clip mids minus mids that are ancestors of another mid of the clip. `fg:c` iff
`M' ⊆ F(c) ∪ A(c)` and `M' ∩ F(c) ≠ ∅` for exactly one `c`; several → `excluded` (overlap);
`bg` iff no mid of `M` is in any `F(c)`; else `excluded`. Custom clips take the role of their
recorded class (`background` → `bg`).

Splits (`data/splits.py`): FSD50K eval → test; dev train/val from the proposed split made
uploader-disjoint (`majority_split`: each uploader to the side with most of its clips; ties →
train; 2,010 clips moved on the real data); ESC-50 folds from
`splits.esc50`; custom by session (`split_groups`, seeded). `prepare` fails if a `(dataset, group)`
spans two splits. Recipes use clips of their own split only.

Activity: RMS envelope in dBFS per `activity.hop_s`; active = `env ≥ peak − threshold` and
`> −90 dBFS`. Stored per dataset as concatenated `env_db` + `offsets` + `clip_ids` + header facts.

Recipe (one JSON object per line):

```json
{"id": "train-000001", "duration_s": 6.0,
 "events": [{"clip_id": "...", "role": "fg|bg", "class": "<key>|null",
             "clip_offset_s": 0.0, "onset_s": 0.0, "dur_s": 0.0, "gain_db": 0.0}],
 "present": ["<key>"], "target": ["<key>"], "target_to_rest_db": 0.0}
```

`render(recipe, sample_rate, library, labels, *, reference_rms_dbfs, peak_limit,
activity_rate_hz=10) -> RenderedMixture`: segments read + downmixed (`ChannelReducer`) +
resampled (`dsp/resample.py`, `resample_poly`); each normalised to `reference_rms_dbfs` over its
active frames, `gain_db` applied, summed into target (fg events of target classes) or rest;
target scaled to `target_to_rest_db` (RMS over the whole mixture; skipped if either side is
silent); `mixture = target + rest` in float32; if `peak > peak_limit`, target and rest are scaled
by the same factor. Returns `mixture`, `target`, `rest` (`AudioBuffer (n, 1)`), `present` /
`target_hot` multi-hots, `class_activity (frames, classes)`. Deterministic.

## Detection (step 05, `soundspy.detection`, `soundspy.training`)

`DetectorNet`: waveform `(B, n @ 32 kHz)` → zero-pad to `input_context_s` (10 s) → `EfficientATMel`
(`dsp/features.py`, parity-tested against EfficientAT) → backbone `features` → `classifier[:5]`
(1280-d) → `head` (`Linear(1280, len(LabelSet))`). The backbone's own 527-row AudioSet layer is
frozen and used for head initialisation (mean of the rows of each class's `audioset` names) and
the zero-shot baseline (max over rows in `F(c)`). Row lists live in the checkpoint
(`ModelSpec.rows`), so inference never needs the ontology.

Checkpoint (`torch.save` dict): `version`, `spec` (`ModelSpec` JSON), `model` (state dict), plus
`epoch`/`val_map` (best) or optimizer/scheduler/scaler/`batch_size`/`pos_weight` (last).
`thresholds.json` (`{"thresholds": {label: float}}`) sits two folders above `best.pt`.

Windows: 1 s cut from a rendered recipe; label = class active ≥ `min_active_s` (0.1 s) in the
window (`render()` activity at `activity_rate_hz` = 100). `DetectionDataset` items are
`(index, epoch)` from `EpochSampler` (training) or `index` (eval, fixed epoch); seeded by
`(seed, index, epoch)`. Workers: one BLAS/OpenMP thread each, `timeout = loader_timeout_s`.

Live: `Detector(SideProcessor)` in the `SEMANTIC` chain (name `detector`): mono ring buffer of
`window_s` at the native rate; a window every `hop_s` samples-exactly; one inference thread
(`soundspy-detector`), skip-when-busy (`skipped`); `Smoother` (EMA `ema_alpha`, hysteresis);
emits `DetectionFrame`. The inference thread warms the model up itself and `configure` waits
for it (CUDA initialises per thread, ~3 s); on the CPU it limits itself to `live.cpu_threads`
PyTorch threads (per-thread setting; idle PyTorch threads otherwise busy-wait). `ProcessorChain.close()` stops the thread when the session releases. No
checkpoint / load failure → chain without detector + `chain.warnings` → session emits
`WarningEvent(code="detector_unavailable")`. Offline: `detect_timeline()` (same windows/hop/
smoothing; overlapping or touching segments of a class merged), `POST /api/recordings/{id}/detect` (413 above `offline.max_seconds`, 503 no model).

## Operation (step 13)

- **Health check** (`soundspy/doctor.py`, `configs/health.yaml`): generators of `Check(id, title, state, text, fix)`; `run_checks(config, checksums=,
  network=, search=, ours_mb=)`. Used by `soundspy doctor`, by `soundspy app` (= `start.ps1`; only warnings and errors are printed, and it
  starts anyway) and by `GET /api/system/check`. `fix` are lines that can be typed. One failing check becomes a warning, never a crash.
- **Free disk space** (`io/disk.py`, `disk` in `default.yaml`): `is_low` (below `warn_free_gb` = 5) → warning `disk_low` when a recording or an
  assistant session begins; `is_full` (below `min_free_gb` = 1) → recording refused with 409, the audio of questions is not kept,
  downloads and caches stop with the amounts. A write that fails in the middle of a conversation → one warning `not_stored`, the conversation goes on.
- **Loading models** (`engine/preload.py`): `ModelResidency.switch(mode)` tells the preloader under way to `give_up()`: it finishes the step
  it is in and loads nothing more. Thirty quick changes therefore cost two loads, not thirty.
- **Ollama's memory** (`llm/models.py`): its `llama-server` keeps answered prompts in RAM (default limit 8 GB, about 0.3 GB each). The user switches that
  off with `LLAMA_ARG_CACHE_RAM=0`; `doctor` checks it. Fallback: after an answer `load_again()` unloads and loads the model when
  Ollama's server and model servers exceed `llm.max_ram_gb` (4); its tray program (`ollama app.exe`, which holds downloaded
  updates in memory) is not counted (`engine/resources.ollama_memory_mb`).
- **Messages** (`core/problems.py`): `explain(exc)`: Sound Spy's own errors are shown as they are; anything else becomes one sentence that names the
  log file. `device_reason(exc)` removes PortAudio's codes. The traceback goes to the log only.
- **After a failed search** the program itself says "… so this is from memory and may be wrong." before the model's answer.
- **Versions:** `soundspy.__version__` = `frontend/package.json` `version` = 1.0.0 (a test compares them); shown in the header and on *About*.

**Long runs of the whole app** (`training/evaluate_app.py`, `soundspy soak --app [soak | switches | turns]`): starts the real server in a
process of its own (port 8799, conversations in a temporary folder, voice muted unless `--aloud`) and drives it like the page, over REST and
WebSocket. Results: `experiments/realtime/app_<kind>.json`.

**End to end** (`training/evaluate_e2e.py`, `soundspy evaluate e2e`, `configs/assistant/e2e_eval.yaml`): owner's prompts × noises × ratios ×
{raw, 10 dB, 20 dB} → recognition → distinct texts → router, tools, model → patterns. Paired bootstrap over prompts. Results: `experiments/e2e/`.

**The evaluation document** (`report.py`, `report_assistant.py`, `report_common.py`, `report_diagrams.py`): `soundspy report` reads result files only.
`experiments/dates.json` holds when each was written (kept by `training/experiment.write_json`: git does not keep file dates).

## Rules, explained

1. **One audio format.** One always-2-D container means mono, stereo and multi-channel
   audio flow through the same functions.
2. **Hardware lives in device profiles.** Moving to another microphone is a config switch
   (`active_device_profile`), not a code change.
3. **`AudioSource` in, `AudioSink` out.** Live microphone and WAV replay are
   interchangeable; `sounddevice` stays isolated in `io/`.
4. **Channel reduction only in `ChannelReducer`.** Downmixing is a design decision made in one
   place; a stray `audio[:, 0]` silently discards the other microphones.
5. **Processors / SideProcessors, chunk-based.** Offline and live share one code path, so real
   time needs no redesign.
6. **`TargetSpec` only.** One way to express what is to be kept, for every mode.
7. **Classes from `classes.yaml` via `LabelSet`.** Class order defines model vector indices.
8. **Library vs API.** The library stays testable and usable from the CLI and notebooks.
9. **Immutable raw recordings.** They can always be reprocessed with a better pipeline.
10. **Config over constants.** Reproducible, comparable experiments.
11. **No hardware in tests.** The suite runs anywhere.
12. **Windows-first.** The development machine is Windows 11.
13–17. Git read-only for Claude Code; adapted third-party code keeps its license header and is
listed in the "Third-party code" section of `project_insights.md`; scope discipline; the step
report is given in chat; `project_insights.md` is updated every step.
18. **Large data on D:.** Datasets, indexes and model caches live under the configured `paths`.
19. **The database is a disposable index of sidecar files.** Nothing is stored only in the DB,
    so it can be rebuilt at any time and schema changes need no migrations.
20–22. Local models only, web search is the only network use; system questions are read-only; one
mode's models in memory.
23. **Web page text is data.** Strangers write it; no method makes a model immune to instructions in it, so nothing may
    follow from them: no tool runs after a page was read.
24. **No personal data in search queries.** Enforced by code (`tools/privacy.py`), not by asking the model.
25. **Secrets only from environment variables.** A key in a file ends up in a commit sooner or later.
26. **Nothing is spoken by the audio thread; speech never breaks an answer.** The voice is an extra; the sound and the text
    must not wait for it.
27. **The health check reads, never repairs.** Ollama and Windows belong to the user; a check that only reads can't break
    anything. Every package and model is listed with its licence (`configs/third_party.yaml`, checked by a test).

## Step plan

| Step | Content | Tab |
|---|---|---|
| 01 | Architecture restructure + app shell | - |
| 02 | Audio capture: devices, profiles, sources/sinks, storage, levels, ChannelReducer; CLI `devices`, `check-mic`, `record`; `GET /api/devices` | - |
| 03 | Live session: engine worker, chunker, speaker sink, Analyzer; WS levels + spectrogram; record button; Semantic tab live monitor | 1 |
| 04 | Data: ontology, collectors (ESC-50, FSD50K, own recordings), splits, foreground/background mixtures; `record-dataset` — **done** (data on D:, recipes in JSONL, `soundspy data …`) | - |
| 05 | Detection: features, multi-label fine-tuning of a pretrained model, chunked inference, detections over WS — **done** (EfficientAT mn10_as, `detection/`, `training/`) | 1 |
| 06 | Extraction baseline (detector-guided masking) + SI-SDR metrics; offline processing with A/B playback — **done** (detector-gated Wiener filter, `extraction/`, run sidecars, rebuildable DB) | 1 |
| 07 | Neural TSE (Waveformer fine-tuned, label-conditioned, streaming); live extraction in the Semantic tab — **done** (`extraction/neural_tse.py`, cache + reverb, method selector) | 1 |
| 07b | Neural extraction v2: silent-frame loss, output gate, LibriSpeech, dynamic mixing, speaker-queue draining — **done** | 1 |
| 07c | Hybrid extraction: DeepFilterNet3 for Speech, Waveformer v1 for the rest, detector-closed / output-reopened gate, real-room benchmark — **done** | 1 |
| 07d | Speech-route gate driven by DeepFilterNet3's output; pause metrics; tuning / held-out real-room sessions — **done** | 1 |
| 08 | Tab 1 finished: measured latency, per-route delay, preloading + warming, device robustness, soak, `soundspy app` / `start.ps1`, tab polish, `soundspy report` → `docs/evaluation.md` — **done** | 1 |
| 09 | Pivot: spatial modules dropped; the voice assistant's speech input: push-to-talk, Tab 1's speech route, faster-whisper, WER evaluation, Assistant tab — **done** | 2 |
| 10 | Local LLM (Ollama, < 4 GB VRAM): model evaluation, streaming chat, conversation memory, tool loop, interruptions — **done** | 2 |
| 11 | Tools: read-only system information; web search with cited sources; hybrid router — **done** (`assistant/tools/`, `soundspy evaluate tools`) | 2 |
| 12 | Text-to-speech (toggle); transcript mode (one Markdown file per session, PDF); fixes of step 11 — **done** (`tts/`, `assistant/transcript.py`, `pdf.py`) | 2 |
| 13 | End-to-end evaluation, robustness, health check, documents, demo, version 1.0.0 — **done** (`training/evaluate_e2e.py`, `evaluate_app.py`, `doctor.py`) | 1, 2 |
