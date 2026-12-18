# Sound Spy: the demonstration (10 minutes)

Two parts of 5 minutes: **Sound Focus**, then the **Assistant**. One presenter, one laptop. The story in
one sentence: *first the laptop learns to hear only what you choose, then an assistant uses that to
understand you through music.*

## Prepare

### The day before

- [ ] Read the whole script aloud once, with the laptop and a timer.
- [ ] On the phone: a **classical piece without singing** and a **song with singing**, both downloaded.
- [ ] A recording of yourself talking over music is in *Recordings and processing* (the fallback for a loud room). If
      not: play the piece, press **Start**, **Record**, talk for half a minute with pauses, **Stop**.

### On the day (15 minutes, with internet)

1. [ ] **Charger plugged in.** On battery the processor is slower and the voice can stutter. **Screen never off** while
       plugged in (Settings > System > Power > Screen and sleep): on this laptop the screen going off puts it to sleep, and
       sleep stops the microphone.
2. [ ] **Ollama** runs (its icon is next to the clock).
3. [ ] **Health check**, in PowerShell in the project folder. Every line should say *OK*; otherwise the line below
       it says what to type:

   ```powershell
   backend\.venv\Scripts\soundspy doctor --search
   ```

4. [ ] **Store the searches** for the questions below (two minutes, at most five of the day's free
       searches). The demonstration then works even if the room has no internet:

   ```powershell
   backend\.venv\Scripts\soundspy assistant warm-cache
   ```

       Every line should begin with `ok`. **Read the answers**: prices and weather change, and you should know
       what will appear on the screen.
5. [ ] Start the app: `.\start.ps1`. The page opens by itself.
6. [ ] **Sound Focus** tab: *Method* Hybrid, *Gate* on, attenuation **40 dB**, *Output* = **System default**, headphones
       plugged in. Press **Start**, tick **Listen**, hear yourself, **Stop**. (*Output* is one setting for both tabs;
       *System default* follows the plug.)
7. [ ] **Assistant** tab: unplug the headphones, **Start**, switch **Speak answers** on, laptop volume about 50 %.
       Ask one question and let it speak: the voice must come from the loudspeakers. If it doesn't: **Stop**, **Rescan
       devices** (under *Speak answers*), **Start**. Then **New conversation**, **Stop**, plug the headphones in again.
8. [ ] Go back to **Sound Focus**. Close other programs, mute notifications (Windows key + N, *Do not disturb*).

On the table: laptop, charger, closed headphones, phone.

## Part 1: Sound Focus (0:00 to 5:00)

Headphones on the presenter. The audience follows the pictures; in the last minute it hears the result.

| Time | Do | Say | What happens |
|---|---|---|---|
| 0:00 | Show the page. | "A microphone hears everything at once. Sound Spy lets me choose: what I select stays, the rest is turned down. Live, on this laptop, without a cloud." | the page, the session is stopped |
| 0:30 | **Start**, tick **Listen**. Talk. | "It recognises seven types of sound, four times a second." | the *Speech* button fills while you talk; input and output spectrogram move together |
| 1:00 | Start the **classical piece** on the phone, one metre away. Keep talking. | "Now there is music as well. Both arrive as one signal." | *Music* fills too; its lines fill the spectrogram |
| 1:20 | Click **Speech**. Talk, then **be silent for 3 seconds**, then talk again. | "I choose speech. Watch what happens when I stop talking. … My voice is back with the first syllable." | upper picture: the music goes on. Lower picture: only the voice; in the pause it turns dark. *Gate closed*, then *open* |
| 2:10 | **Space** (Bypass), talk, **Space** again. | "This is what the microphone really hears. … And this is what I hear." | *Bypass: unprocessed*, the music is back; then only the voice |
| 2:40 | Deselect **Speech**, select **Music**. Talk over it. | "The other way round: now my voice is the disturbance." | another route (*Waveformer*), the voice is turned down, the music stays |
| 3:10 | Select **Speech**, deselect **Music**. Play the **song**. | "An honest limit: a singer is a voice. The program has no reason to remove them." | the singing stays, the instruments fade |
| 3:40 | **Stop**. Open *Recordings and processing*, the recording with **Process** already done; unplug the headphones, or choose the loudspeakers. Play, switching **Original / Processed**. | "So that everybody can hear it." | the same sentence with and without music |
| 4:30 | Show the pause figure in `docs/evaluation.md`. | "In a real room the music in the pauses is 33 to 42 decibels quieter, 0.3 % of the speech is cut, and the delay is 0.2 seconds, measured with sound and not taken from the data sheet." | |

**If something goes wrong in part 1**

| Problem | Do |
|---|---|
| The room is loud, *Speech* is always lit | Choose the prepared recording as **Source** instead of the microphone: it plays in a loop, everything else stays the same. |
| No sound in the headphones | Is *Listen* ticked, *Mute* off (key **M**), the right **Output** chosen? Otherwise **Stop**, **Rescan devices**, **Start**. |
| *The session stopped* (a plug came loose) | Plug it back in, **Restart**. Say: "It notices that the device is gone, and says so." |
| It howls | *Listen* is on with loudspeakers: press **M**, put the headphones on. |
| Nothing works | Play the processed recording in *Recordings and processing* (3:40) and go on with part 2. |

## Part 2: the Assistant (5:00 to 10:00)

Headphones off; the laptop's loudspeakers are part of the show. Hold the button (or **Space**), ask, let go. Ask the questions
**as they stand here**: then the stored searches are found.

| Time | Do | Say or ask | What happens |
|---|---|---|---|
| 5:00 | **Assistant** tab, **Start**. | "The same technique now feeds an assistant. It listens, thinks and speaks on this laptop: three neural networks share 4 gigabytes of memory. Only a web search leaves the computer." | ready after 6 to 13 s; talk meanwhile |
| 5:30 | Ask. | **"Which graphics card does this laptop have?"** | the text within a second; the step *Read from this computer*; a spoken answer with the name of the card |
| 6:00 | Ask, let it speak two sentences, then **hold the button and talk over it**. | **"What is the difference between RAM and storage?"** … "Stop, thank you." | the voice is silent at once, and its own words are not in your next question |
| 6:40 | Play the **classical piece** on the phone, rather loud. Ask. | **"Who won the Nobel Prize in Physics in 2026?"** | understood over the music; *Searched the web*; names that the model cannot know, with numbers like [1]. Open a source |
| 7:20 | Stop the music. | "In our test with 1,480 noisy recordings, this step raised the right answers from 67 to 76 per cent when the noise is louder than the voice. When it is quieter, it makes no difference, and we say so." | |
| 7:45 | Switch **Transcript mode** on, *Include the earlier questions?* **Yes**. Ask. | **"How much does the Raspberry Pi 5 with 16 gigabytes cost now?"** | a price with its source |
| 8:20 | Ask. | **"When was Blender 9.0 released?"** "There is no Blender 9.0. A language model likes to invent a date." | the answer says that the pages don't contain it |
| 8:50 | Ask. | **"What is the weather in Cluj today?"** | *Cluj* is written correctly: the recogniser was told which names matter |
| 9:15 | **Download PDF**, open it. | "The whole conversation with its sources." | the PDF, the links can be clicked |
| 9:35 | **System check** at the top right. | "And it tells you what is missing on another computer. Thank you." | the list, all green |

Too slow? Leave out 8:50. Too fast? Ask **"What is the latest NVIDIA driver?"**, or let the audience
ask about the laptop ("How full is drive D?").

**If something goes wrong in part 2**

| Problem | Do |
|---|---|
| The room is too loud, the microphone fails, or it misheard you twice | **Type** the question into the field under the conversation. Everything else is the same, the voice too. |
| *Ollama isn't running* | Start it from the Start menu and ask again; nothing else needs a restart. |
| No internet | The questions above still work: their searches are stored. Others begin with "I can't reach the internet right now, so this is from memory and may be wrong." That is a feature worth showing. |
| *Web search limit reached; using Wikipedia* | The same: stored questions still work. |
| The voice stutters | Is the charger plugged in? Otherwise switch *Speak answers* off; the text does not depend on it. |
| An answer is wrong | Open its source and compare. "This is why it names its sources." |

## Questions that will be asked

| Question | Short answer |
|---|---|
| Why not simply use a cloud service? | The task was to do it locally: private, and without a connection. It fits into 4 GB of graphics memory. |
| Did you train it yourselves? | Detection and the extraction of six sound types were fine-tuned on this laptop (9 hours). Speech enhancement, recognition, language model and voice are published models, chosen by measurements. |
| Can it separate two people? | No. That needs several microphones, or a sample of the voice. It is the first item of the future work. |
| What about the delay? | 222 ms, 150 of them in the sound devices. Fine for listening through headphones, too long for a hearing aid. |
| Can a web page trick the assistant? | It can change the words of one answer. It cannot start anything: after a page is read, no tool runs. |
| Why does it answer wrongly sometimes? | A language model of this size knows little. That is why figures are checked against the pages and sources are shown. |

Other questions for the audience belong in `backend/configs/assistant/demo_questions.txt`, one per line; run
`warm-cache` again after a change.
