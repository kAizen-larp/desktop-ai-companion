# Desktop AI Companion

> 🚧 **Work in progress.** I'm building this in public, and the code changes often.

Most AI assistants sit in a text box and wait. They can't see that it's 3 AM, notice you've been stuck for an hour, or tell how you're feeling, and they never speak first.

This project is an **embodied, emotionally aware AI companion**. She lives in a small floating window on your desktop and shares the room with you. She listens all the time, sees through the webcam, reads how you feel, decides for herself when to talk, and answers out loud in an expressive voice. Her face and body react to her own emotions. It all runs on an ordinary laptop with **no GPU**, using free tools.

![The character in three moods](docs/preview.png)

*Her art is swappable: drop in your own character frames (see [Character art](#character-art)).*

## Where this is going: Kaya

This project and [Kaya](https://github.com/kAizen-larp/kaya) are now one project. Kaya wakes when I clap and say her name, wears the character I made here, and talks through a live voice call.

This repo is where it started. It can still do things Kaya can't yet, like speaking first and reading my mood through the webcam, so I'm keeping it up while I bring those over. New work happens in [Kaya's repo](https://github.com/kAizen-larp/kaya).

---

## What it does

1. **Always-on listening.** A streaming microphone pipeline with adaptive voice-activity detection and on-device speech recognition ([faster-whisper](https://github.com/SYSTRAN/faster-whisper), int8 on CPU). It also has echo suppression (she mutes herself while speaking) and filters out speech recognition hallucinations.
2. **Deciding when to speak.** A multimodal LLM gets what it overheard, a live webcam frame and its memory. It then chooses whether to reply, stay quiet, or check in on its own. There are no fixed command words: "go to sleep", "let me focus" or calling her over all work in your own words.
3. **Reading emotion.** She reads your mood from your words, from vocal cues such as loudness and speech rate, and **from your face**: a face detector ([YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)) and an emotion model ([FER+](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)) run locally on the CPU every 1.5 s. If you look stressed, sad, surprised or happy for a while, she reacts on her own, before you say anything (with cooldowns so she doesn't nag).
4. **Low latency.** Speech is transcribed phrase by phrase *while you are still talking*, the LLM runs with minimal thinking, the fastest model is picked by a startup speed test (and swapped out if it gets slow), her voice starts on the first few words instead of the first full sentence, and common openers ("Wait, what?", "Oh my god,") are pre-voiced. Measured on a CPU-only laptop: speech-to-text after you stop talking went from 1.85 s to 0.92 s.
5. **Expressive voice.** An offline neural TTS ([Kokoro](https://github.com/thewh1teagle/kokoro-onnx)) with emotion-specific pacing, pitch, pauses and laughter. Microsoft Edge voices are a fallback.
6. **Emotions that change mid-reply.** A reply can carry several mood tags (`[teasing] Oh so NOW you remember me? [shy] ...okay fine, I missed you too.`), and her face switches between sentences. The personality is written to be warm and varied: sincere apologies, shyness, worry, pride, not constant sarcasm.
7. **Embodiment.** An emotion-driven animation engine: spring-physics head motion, perspective "3D" turns, crossfaded expressions and blinking, and mood-specific body language with some randomness. It can also play short video clips, with mouth motion gated by voice energy.
8. **Long-term memory.** Persistent and local. She remembers what matters to you across days.
9. **Proactive.** Every so often she speaks up by herself to nudge you to drink water, cheer you on, or tease you for being on your phone. She respects "don't disturb".

## How it works

```
 mic ──► VAD ──► faster-whisper ──┐
                                  ├──► LLM (Gemini, streaming) ──► mood + control tags
 webcam frame ────────────────────┤          │                         │
 memory (local JSON) ─────────────┘          ▼                         ▼
                                   sentence splitter ──► Kokoro TTS ──► speaker
                                                                       │ voice energy
                                   animation engine (springs, warps, clips) ◄┘
                                          │
                                   borderless always-on-top Tk window
```

The LLM marks every reply with a mood tag (`[happy]`, `[teasing]`, `[sad]`, …) and can add control tags like `<sleep>`, `<quiet>`, `<show>` or `<remember: …>`. The app strips the tags out of the stream and uses them to drive the animation, voice and memory.

## Quick start (Windows)

1. Install **Python 3.11+** (tick *Add to PATH*).
2. Get a free Gemini API key at https://aistudio.google.com/apikey.
3. Copy `.env.example` to `.env` and paste your key into `GEMINI_API_KEY=`.
4. Double-click **`Start Companion.bat`**. The first run creates a virtual environment, installs everything and downloads the voice model (about 350 MB), so it takes a few minutes.

Manual alternative:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python companion.py
```

With no API key, the app falls back to a local [Ollama](https://ollama.com) model.

## Configuration

All settings live in `.env` (see `.env.example`):

| Setting | What it does |
|---|---|
| `COMPANION_NAME` | Her name (default `Nova`) |
| `COMPANION_CALLS_ME` | What she calls you |
| `TTS_ENGINE` / `KOKORO_VOICE` | Voice engine and voice |
| `USE_CAMERA`, `SHARE_SCREEN` | What she can see |
| `WHISPER_SIZE` | Speech model size (`tiny.en` is fastest) |
| `POKE_MIN_MINUTES`, `POKE_MAX_MINUTES` | How often she speaks up on her own |

To change her personality, edit `PERSONALITY` near the top of `companion.py`.

## Character art

The window looks in `character/` for frames named `<mood>_<frame>.png`:

- moods: `neutral, happy, teasing, annoyed, sleepy, shy, excited, sad, surprised`
- frames: `idle`, `talk`, `blink` (512×640, on a black background)
- optional: `left_idle.png` / `right_idle.png` side views, `face_box.txt` (face crop for the bubble), and a `clips/` folder of short `.mp4` loops (`idle_*`, `talk_*`, `<mood>_*`)

If a mood is missing, the app uses the neutral frames instead. `make_character.py` can generate a full set from one reference image with Gemini's image model.

`make_mood_loops.py` turns those stills into short reaction loops for free, with no video model: affine head motion with springs, crossfades, and procedural face touches (image warps that lift eyebrows or pull down mouth corners, a drawn wink, closed-eye blink frames from inpainting, tears, blush and sparkles).

## Tools in this repo

| File | Purpose |
|---|---|
| `companion.py` | The app |
| `make_character.py` | Generate character frames from a reference image |
| `make_clips.py` | Generate short video clips (Veo, needs access) |
| `make_mood_loops.py` | Make free reaction loops (sad, sleepy, annoyed, surprised, excited, teasing) from the stills |
| `voice_samples.py` | Listen to voices and pick one |
| `diag.py` | Check the camera, mic, speech recognition, LLM and TTS one by one |

## Tech stack

Python · Tkinter · Pillow · OpenCV · sounddevice · NumPy · faster-whisper · Google Gemini API (google-genai) · Kokoro-ONNX · edge-tts · pygame

## Engineering notes

- **Crash hunting:** the process died silently about 9 s after starting. The cause turned out to be the audio-listener object being garbage-collected while its PortAudio stream was still running. Faulthandler logging and component-by-component diagnostics found it.
- **Stable springs:** the head-motion springs use substeps, clamps and a NaN guard, so frame-time spikes can't blow up the animation.
- **Hung requests:** an API call that never returned left her silent with no error. Every LLM call now has a timeout, and network and rate-limit errors are retried or reported.
- **Blinks that weren't:** several moods had "blink" frames that were byte-for-byte copies of the open-eye frame. They're now generated by inpainting the eyes and drawing closed lids.
- **Demo recorder:** creating `record.flag` makes the app record exactly what the window shows plus her voice, for clean demo videos.
- **Live reload:** the app watches its own source file and restarts itself when it changes, and logs crashes to a file.

## Research behind the ideas

1. Deng et al., *A Survey on Proactive Dialogue Systems*, IJCAI 2023. https://arxiv.org/abs/2305.02750
2. Deng et al., *Towards Human-centered Proactive Conversational Agents*, SIGIR 2024. https://arxiv.org/abs/2404.12670
3. Lian et al., *A Survey of Deep Learning-Based Multimodal Emotion Recognition: Speech, Text, and Face*, Entropy 2023. https://doi.org/10.3390/e25101440
4. Cassell & Thórisson, *The Power of a Nod and a Glance*, MIT Media Lab. https://www.media.mit.edu/gnl/publications/cassell-thor-abs.html
5. De Freitas et al., *AI Companions Reduce Loneliness*. https://arxiv.org/abs/2407.19096

## Roadmap

- [x] Reading facial expressions
- [x] All moods animated
- [x] Real lip-sync (in [Kaya](https://github.com/kAizen-larp/kaya))
- [ ] A stronger speech-emotion model
- [ ] Cross-platform window (macOS / Linux)
- [ ] A small user study

## A note on responsibility

AI companions can ease loneliness when people feel heard, but human contact still matters most. The goal is presence that nudges people back toward each other, not a replacement for them.

## License

Copyright © 2026 Kritarth Jain. All rights reserved. The code and character art are public to view, but may not be copied, reused or redistributed without permission. See [LICENSE](LICENSE).
