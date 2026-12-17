# Sound Spy: the demo

Two parts: the **Sound Focus** tab (5 minutes) and the **Assistant** tab (5 minutes). One presenter,
the laptop, **closed headphones** on the presenter for part 1 (the audience watches the screen and
hears the result through the laptop speakers only in its last step, at low volume), a phone with a
classical piece and a song with vocals, and a looping recording as the fallback for a noisy room.

# Part 1: Sound Focus

## Before the audience arrives (5 min)

1. Windows audio enhancements **off** for the microphone (they were off for every measurement).
2. Start the app: `.\start.ps1` in the project folder. The page opens at
   `http://127.0.0.1:8765/`; wait until the session bar no longer says *Preparing models*
   (about 10 s after a fresh start).
3. Press **Start**, put the headphones on, tick **Listen** (confirm "I'm using headphones"),
   volume about −6 dB. Check that you hear yourself. **Stop**.
4. In **Listen**: method **Hybrid (recommended)**, Gate on, attenuation **40 dB**.
5. Fallback ready: in *Recordings and processing* there is a recording of you talking over
   music (`test_music_and_speech_...`); in the session bar's **Source** choose it to play it in a
   loop instead of the microphone.

## Show it

| Time | Do | The audience sees / hears |
|---|---|---|
| 0:00 | One sentence: "Sound Spy lets you choose what you hear: the chosen sound types stay, everything else is turned down, live." Point at the three areas: Listen, Sounds, Visuals. | The page, the session bar idle. |
| 0:20 | **Start**. Talk normally. | *Sounds*: the Speech chip fills while you talk (live probability). *Visuals*: input and output meters move together, the spectrogram scrolls. Session bar: route, gate, delay. |
| 0:50 | Play **classical music** from the phone, about a metre from the laptop, and keep talking. Click **Speech**. | Speech chip selected; the lower (output) spectrogram keeps the voice's harmonics, the music's bands fade. Session bar: *speech enhancer · Gate open* while you talk, *Gate closed* in your pauses. |
| 1:30 | Pause for two or three seconds, then talk again. | In the pause the output meter drops to the bottom and the output spectrogram goes dark; the first word comes back at once (the gate reopens within milliseconds). |
| 2:00 | Press **Space** (Bypass), talk a few seconds, press **Space** again. Unplug one headphone ear for the audience or describe it. | *Bypass: unprocessed* in the session bar: the music is back, at the same delay; Space again: only the voice. |
| 2:40 | Deselect Speech, select **Music**. | Route changes to *Waveformer*; now the music stays and the voice is turned down (the delay drops, the Waveformer route needs 10.6 ms instead of 40). |
| 3:20 | Play the **song with vocals**, select **Speech** again. | Honest limitation: the singer is a voice too, so the song's vocals stay (the evaluation's *song* rows). |
| 3:50 | Open *Details* in the session bar. | Real-time factor well below 1, 0 underruns, the delay estimate (and the measured value, if `soundspy measure-latency` was run). |
| 4:20 | **Stop**. Open *Recordings and processing*, process a recording with Speech, play **Original / Processed** with the A/B player. | The same processing offline, switchable sample-aligned. |
| 4:50 | Close: "The numbers behind this are in the evaluation: in the real room the pauses are 33-42 dB quieter with classical music, speech is cut in 0.3 % of its frames." | `docs/evaluation.md`, the pause figure. |

## If something goes wrong

- **Noisy room** (other people talking, the detector hears speech everywhere): use the looping
  recording as the **Source** (step 5 above): the same demo, repeatable, no microphone needed.
- **No sound in the headphones**: Listen ticked? Mute off (key **M**)? Volume not at −40? The
  right **Output** device in the Listen area (**Rescan devices** after plugging the headphones
  in, with the session stopped)?
- **The session stops with an error** (headphones or microphone unplugged): plug back in, press
  **Restart**.
- **"Preparing models…" for long**: the first start after launching the app loads the models
  (about 10 s); it only happens once per launch.
- **Howling**: Listen is on with the laptop speakers. Headphones, or Listen off.
- **The page says the backend is not reachable**: the `start.ps1` window was closed; start it
  again, the page reconnects by itself.

# Part 2: the Assistant

## On the day of the demonstration

1. Ollama runs (its icon is next to the clock) and the laptop is **plugged in**.
2. **Store the searches** (within 24 hours before the demo; about two minutes; costs at most five
   of the roughly 50 free searches a day):

   ```powershell
   cd backend; .venv\Scripts\activate
   soundspy assistant warm-cache
   ```

   It asks the questions below once. Every line should begin with `ok`, and the last line says how
   many searches are stored. Read the answers: prices and news change, so you should know what will
   be on the screen. Then the demo needs no new search, also without the search service.
3. Open the **Assistant** tab, press **Start** (6 to 13 s), switch **Speak answers** on (the voice
   loads in about 3 s) and take the headphones out: the laptop speakers are part of the show. Volume
   about 50 %. Ask one question, let it speak, press **New conversation**.
4. Other questions for the audience live in `backend/configs/assistant/demo_questions.txt`. After a
   change there, run `warm-cache` again.

## Show it

Hold the button (or **Space**), ask, let go. Say the questions as they stand here: then the stored
search is found.

| Time | Do | The audience sees / hears |
|---|---|---|
| 0:00 | One sentence: "The same speech enhancement now feeds an assistant. It listens, thinks and speaks on this laptop; only a web search leaves it." | The tab, *Ready*. |
| 0:20 | **"Which graphics card does this laptop have?"** | The text of the question within a second, the step *Read from this computer: …*, a short answer, spoken. |
| 0:50 | **"What is the difference between RAM and storage?"** Let it speak two sentences, then **hold the button and talk**. | No tool: the answer comes from the model. The voice stops the moment the button goes down, and its own words do not appear in your next question. |
| 1:20 | **"What is the latest NVIDIA driver?"** | The step *Searched the web: …*, an answer with numbers like [1], the sources under it. Open one. |
| 2:00 | **"Who won the Nobel Prize in Physics in 2026?"** | Something the model cannot know by itself: found, with sources. |
| 2:30 | Switch **Transcript mode** on; answer **Yes** to "Include the earlier questions?". | From now on the conversation is written down. |
| 2:45 | Play music on the phone and ask **"How much does the Raspberry Pi 5 with 16 gigabytes cost now?"** | The question is understood over the music: that is part 1 at work. |
| 3:20 | **"What is the weather in Cluj today?"** | *Cluj* is written correctly (the recogniser was given the names it must know). |
| 3:45 | **"When was Blender 9.0 released?"** | Honest behaviour: what the pages do not say is not made up, or it is marked *(the sources don't state this)*. |
| 4:20 | **Download PDF**, open it. | The whole conversation with clickable sources and page numbers. |
| 4:45 | Open **Past conversations**. | Earlier ones can be read, downloaded, deleted. They exist only on this laptop. |

## If something goes wrong

- **The note "Ollama is not running"**: start Ollama from the Start menu; the tab notices it by
  itself. Questions are still turned into text meanwhile.
- **"Web search limit reached; using Wikipedia"**: the free searches of the day are used up. Stored
  questions still work; new ones are answered from Wikipedia, which knows no prices and little news.
- **The room is loud or the microphone fails**: type the question into the box under the conversation.
  Everything else is the same, also the voice.
- **The voice is late or stutters**: is the laptop plugged in? Otherwise switch *Speak answers* off;
  the text does not depend on it.
- **It understood something else**: hold the button and ask again; the newest question wins.
