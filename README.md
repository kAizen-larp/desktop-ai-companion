# Desktop AI Companion

> 🚧 **Work in progress.** I'm building this in public, and the code changes often.

Most AI assistants sit in a text box and wait. They can't see that it's 3 AM, notice you've been stuck for an hour, or tell how you're feeling, and they never speak first.

This project is an **embodied, emotionally aware AI companion**. She lives in a small floating window on your desktop and shares the room with you. She listens all the time, sees through the webcam, reads how you feel, decides for herself when to talk, and answers out loud in an expressive voice. Her face and body react to her own emotions. It all runs on an ordinary laptop with **no GPU**, using free tools.

![The character in three moods](docs/preview.png)

*Her art is swappable: drop in your own character frames (see [Character art](#character-art)).*

---

## What it does

1. **Always-on listening.** A streaming microphone pipeline with adaptive voice-activity detection and on-device speech recognition ([faster-whisper](https://github.com/SYSTRAN/faster-whisper), int8 on CPU). It also has echo suppression (she mutes herself while speaking) and filters out speech recognition hallucinations.
2. **Deciding when to speak.** A multimodal LLM gets what it overheard, a live webcam frame and its memory. It then chooses whether to reply, stay quiet, or check in on its own. There are no fixed command words: "go to sleep", "let me focus" or calling her over all work in your own words.
3. **Reading emotion.** She reads your mood from your words and from vocal cues such as loudness and speech rate, and adjusts her tone to match.
4. **Low latency.** Replies stream sentence by sentence, and the next sentence is synthesized while the current one plays. First words come in about **1.5–3 s** on a CPU-only laptop.
5. **Expressive voice.** An offline neural TTS ([Kokoro](https://github.com/thewh1teagle/kokoro-onnx)) with emotion-specific pacing, pitch, pauses and laughter. Microsoft Edge voices are a fallback.
6. **Embodiment.** An emotion-driven animation engine: spring-physics head motion, perspective "3D" turns, crossfaded expressions and blinking, and mood-specific body language with some randomness. It can also play short video clips, with mouth motion gated by voice energy.
7. **Long-term memory.** Persistent and local. She remembers what matters to you across days.
8. **Proactive.** Every so often she speaks up by herself to nudge you to drink water, cheer you on, or tease you for being on your phone. She respects "don't disturb".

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

## Tools in this repo

| File | Purpose |
|---|---|
| `companion.py` | The app |
| `make_character.py` | Generate character frames from a reference image |
| `make_clips.py` | Generate short video clips (Veo, needs access) |
| `voice_samples.py` | Listen to voices and pick one |
| `diag.py` | Check the camera, mic, speech recognition, LLM and TTS one by one |

## Tech stack

Python · Tkinter · Pillow · OpenCV · sounddevice · NumPy · faster-whisper · Google Gemini API (google-genai) · Kokoro-ONNX · edge-tts · pygame

## Engineering notes

- **Crash hunting:** the process died silently about 9 s after starting. The cause turned out to be the audio-listener object being garbage-collected while its PortAudio stream was still running. Faulthandler logging and component-by-component diagnostics found it.
- **Stable springs:** the head-motion springs use substeps, clamps and a NaN guard, so frame-time spikes can't blow up the animation.
- **Live reload:** the app watches its own source file and restarts itself when it changes, and logs crashes to a file.

## Research behind the ideas

1. Deng et al., *A Survey on Proactive Dialogue Systems*, IJCAI 2023. https://arxiv.org/abs/2305.02750
2. Deng et al., *Towards Human-centered Proactive Conversational Agents*, SIGIR 2024. https://arxiv.org/abs/2404.12670
3. Lian et al., *A Survey of Deep Learning-Based Multimodal Emotion Recognition: Speech, Text, and Face*, Entropy 2023. https://doi.org/10.3390/e25101440
4. Cassell & Thórisson, *The Power of a Nod and a Glance*, MIT Media Lab. https://www.media.mit.edu/gnl/publications/cassell-thor-abs.html
5. De Freitas et al., *AI Companions Reduce Loneliness*. https://arxiv.org/abs/2407.19096

## Roadmap

- [ ] Real lip-sync
- [ ] A stronger speech-emotion model
- [ ] Cross-platform window (macOS / Linux)
- [ ] A small user study

## A note on responsibility

AI companions can ease loneliness when people feel heard, but human contact still matters most. The goal is presence that nudges people back toward each other, not a replacement for them.

## License

Copyright © 2026 Kritarth Jain. All rights reserved. The code and character art are public to view, but may not be copied, reused or redistributed without permission. See [LICENSE](LICENSE).
