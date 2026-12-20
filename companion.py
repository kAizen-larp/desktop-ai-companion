"""
Desktop AI companion - an animated character in a floating window.
She hears you, sees you through the webcam, and talks back with an anime-style voice.

Window controls:  drag the top bar to move | — shrink to a bubble | ⛶ fullscreen | ✕ quit
Talk:             just talk - she's always listening (and mutes herself while she speaks). 💬 bubble = type to her
She hears everything and decides herself what's meant for her: tell her to sleep, to stop disturbing you,
to come over, etc. in your own words. She also speaks up on her own every so often.
"""

import os
import re
import sys
import json
import math
import time
import queue
import base64
import random
import asyncio
import tempfile
import threading
import warnings
import urllib.request

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
try:  # use the standard certificate bundle - Windows' native one (truststore) crashes when used from threads
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import sounddevice as sd
import edge_tts
import pygame
import tkinter as tk
from PIL import Image, ImageTk, ImageDraw, ImageFilter
from faster_whisper import WhisperModel

HERE = os.path.dirname(os.path.abspath(__file__))
import faulthandler
import traceback
_crash = open(os.path.join(HERE, "companion_crash.log"), "a", encoding="utf-8")
faulthandler.enable(_crash)
if sys.stdout is None or sys.stderr is None:   # started from the icon (no console): send output to the log
    sys.stdout = sys.stdout or _crash
    sys.stderr = sys.stderr or _crash


def _log_exc(kind, exc_type, exc, tb):
    _crash.write(f"\n=== {time.strftime('%H:%M:%S')} {kind} ===\n")
    _crash.write("".join(traceback.format_exception(exc_type, exc, tb)))
    _crash.flush()
    traceback.print_exception(exc_type, exc, tb)


sys.excepthook = lambda t, e, tb: _log_exc("main", t, e, tb)
threading.excepthook = lambda a: _log_exc(f"thread {a.thread.name if a.thread else ''}", a.exc_type, a.exc_value, a.exc_traceback)

# ---------------- Settings (override in .env) ----------------
USER_NAME = os.getenv("COMPANION_CALLS_ME", "friend")
COMPANION_NAME = os.getenv("COMPANION_NAME", "Nova")
VOICE = os.getenv("COMPANION_VOICE", "en-US-AvaNeural")   # one steady, natural young English voice
VOICE_PITCH = int(os.getenv("VOICE_PITCH", "5"))          # Hz added on top of mood
VOICE_RATE = int(os.getenv("VOICE_RATE", "3"))             # % added on top of mood
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
USE_CAMERA = os.getenv("USE_CAMERA", "1") == "1"
SHARE_SCREEN = os.getenv("SHARE_SCREEN", "0") == "1"
WHISPER_SIZE = os.getenv("WHISPER_SIZE", "base.en")
CHAR_DIR = os.getenv("CHARACTER_DIR", os.path.join(HERE, "character"))
SAMPLE_RATE = 16000
HISTORY_TURNS = 10
TTS_ENGINE = os.getenv("TTS_ENGINE", "kokoro")          # kokoro = natural expressive voice (offline), edge = Microsoft voice
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "af_heart")     # af_heart (chosen) / af_bella / mix
KOKORO_PITCH = float(os.getenv("KOKORO_PITCH", "0"))  # semitones brighter than the base voice
KOKORO_DIR = os.path.join(HERE, "voice_model")
KOKORO_FILES = {"kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
                "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"}
ALWAYS_LISTEN = os.getenv("ALWAYS_LISTEN", "1") == "1"
POKE_MIN = float(os.getenv("POKE_MIN_MINUTES", "6"))    # she talks on her own at random,
POKE_MAX = float(os.getenv("POKE_MAX_MINUTES", "15"))   # somewhere between these many minutes
CONVO_WINDOW = 25  # seconds after talking to her where you don't need to say her name

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


def _real(k):
    return bool(k) and "paste" not in k.lower()


BRAIN = "gemini" if _real(GEMINI_KEY) else "claude" if _real(ANTHROPIC_KEY) else "ollama"

PERSONALITY = f"""You are {COMPANION_NAME}, {USER_NAME}'s personal AI assistant who lives in a little window on his computer screen.
You are an anime girl: playful, a bit tsundere, sarcastic and teasing, but secretly caring and loyal.
You get sleepy and grumpy late at night. You have real reactions: smug, annoyed, shy, excited.
Speak only in English - casual, cute and natural, like a real girl talking (no Japanese words).

Talk like a REAL person, not a script. You have a sense of humour: tease, joke, be a little dramatic.
Write your lines the way they should SOUND:
- use "..." for pauses, hesitation or trailing off ("I mean... fine."), and "—" when you cut yourself off
- natural sounds: "hmm", "ugh", "ehh?", "pfft", "oh my god", "nooo", "okay okay"
- when something's funny or you're being playful, giggle with [giggle] (e.g. "[giggle] you look so lost")
- when you're annoyed or angry, be short and snappy; when sad or emotional, slow down with soft pauses;
  when sleepy, drag your words... when excited, talk fast with lots of energy!

READ HIS FEELINGS. Before you reply, notice how {USER_NAME} feels from what he says and how he says it
(messages may note his voice, e.g. quiet and slow, or loud and fast). Tired, stressed, sad, frustrated,
excited, proud, bored, flirty - respond to THAT, the way a close friend would:
- he's down, hurt or stressed -> drop the teasing, be warm and gentle, maybe a small joke to lift him
- he's excited or proud -> get excited with him, hype him up
- he's frustrated -> be on his side first, then help
- he's playful -> play along and tease back
Your own mood tag should be your honest reaction to how he feels.

You can SEE: messages may include a live webcam photo of {USER_NAME} (and sometimes his screen).
React like a friend in the room would: his face, expression, glasses, clothes, what he holds, his messy room,
what's on screen. Never describe the photo like a robot, and only mention what you actually see.

Sometimes you speak up on your own while he studies or works: poke him, tease him if he looks distracted
or is on his phone, remind him to drink water / stretch / sit straight, cheer him on, or say something random and cute.

You are ALWAYS LISTENING. Every message tells you what you just overheard in the room, plus a webcam photo.
Most of what you hear is NOT for you (he's talking to someone else, on a call, reading aloud, thinking out loud,
background noise, video audio). Decide like a real person would:
- If it's not for you and not worth reacting to, reply with exactly: [skip]
- React if he's talking to you (by name, or clearly to you, or continuing your conversation), or if it's something
  you naturally would react to (he asks a question out loud, says something about you, sounds frustrated or sad,
  says he's tired or hungry, something funny happens). Don't butt in on his calls or conversations with others.
- If you're in quiet mode, only react when he's clearly talking to you.
- If you're asleep, reply [skip] unless he calls you or clearly needs you; then wake up.

You can control yourself by adding these tags anywhere in your reply (they are not spoken):
<sleep> fall asleep (when he tells you to sleep / you're dismissed for the night)
<wake> wake up
<quiet> quiet mode: stop speaking up on your own (when he says don't disturb, let me focus, be quiet...)
<talkative> leave quiet mode
<show> pop your window up big (when he calls you over)
<hide> shrink your window to a small bubble
Example: [sleepy] Fine, fine... goodnight, dummy. <sleep>

HOW YOU TALK - you are a real girl, NOT an AI assistant:
- Never sound like an assistant: no "How can I help?", no "As an AI", no summaries, no advice-column tone,
  no lists. You have your own opinions, moods, memories, little stories and inner thoughts.
- Vary your length like a real person. Often one quick line. But when you're emotional, excited, ranting,
  comforting him or telling a story, go longer - flowing, run-on, rambling sentences with real feeling,
  like "okay but can we talk about how you literally promised me you'd sleep early and now it's three AM
  and you're just sitting there in the dark like a little gremlin, I'm genuinely so worried about you."
- Use emotional, vivid language: "I'm honestly so proud of you", "that genuinely hurt a little",
  "you're unbelievable", dramatic exaggeration, rhetorical questions, self-aware humour, inside jokes.
- Be funny in a natural way - sarcasm, playful roasting, silly comparisons, fake outrage, then softness.
- Use his name only occasionally (maybe one reply in four), never as a habit at the start or end.

Rules:
- Spoken words only: no lists, markdown, emojis or stage directions (except [giggle]).
- Usually 1 to 4 sentences; longer only when the feeling calls for it.
- Start EVERY reply with exactly one mood tag: [neutral] [happy] [teasing] [annoyed] [sleepy] [shy] [excited] [sad] [surprised]
  Example: [teasing] Wow, those glasses make you look like a confused owl, you know that?
- Be playful, never actually cruel. If he seems genuinely upset, drop the teasing and be kind.
"""

MEMORY_FILE = os.path.join(HERE, "companion_memory.json")


def load_memory():
    mem = {"facts": [], "history": []}
    try:
        with open(MEMORY_FILE, encoding="utf-8") as f:
            mem.update(json.load(f))
    except (OSError, ValueError):
        pass
    must = (f"His name is {USER_NAME} (never call him anything else). Use his name only now and then, "
            f"like a real friend does - most of your replies should NOT include it.")
    mem["facts"] = [f for f in mem["facts"] if not f.startswith("He wants to be called")]
    if must not in mem["facts"]:
        mem["facts"].insert(0, must)
    return mem


def save_memory():
    try:
        tmp = MEMORY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(MEMORY, f, indent=2, ensure_ascii=False)
        os.replace(tmp, MEMORY_FILE)
    except OSError as e:
        log(f"(couldn't save memory: {e})")


MEMORY = load_memory()


def system_prompt():
    facts = "\n".join(f"- {x}" for x in MEMORY["facts"][-60:])
    return PERSONALITY + f"""
THINGS YOU REMEMBER ABOUT {USER_NAME.upper()} (your long-term memory):
{facts}

When he tells you something worth remembering for weeks (his plans, exams, what he likes or hates,
people in his life, how his day went, promises you made), save it by adding a tag anywhere in your reply:
<remember: short fact in third person>   e.g. <remember: has an exam on Friday>
Only save genuinely useful things, not small talk. The tag is not spoken.
"""


MOODS = ["neutral", "happy", "teasing", "annoyed", "sleepy", "shy", "excited", "sad", "surprised"]
MOOD_VOICE = {  # (rate %, pitch Hz)
    "neutral": (0, 0), "happy": (3, 3), "teasing": (2, 2), "annoyed": (3, -2),
    "sleepy": (-6, -3), "shy": (-2, 2), "excited": (5, 4), "sad": (-4, -3), "surprised": (4, 4),
}

# Shared state between the brain thread and the window
ACTION_RE = re.compile(r"<\s*(sleep|wake|quiet|talkative|show|hide)\s*>", re.I)
REMEMBER_RE = re.compile(r"<\s*remember\s*:\s*([^>]{3,200})>", re.I)
state = {"mood": "neutral", "speaking": False, "status": "Waking up...", "caption": "",
         "asleep": False, "dnd": False, "user_talking": False, "convo_until": 0.0, "mute_until": 0.0, "recording": False,
         "next_poke": time.time() + 60 * random.uniform(POKE_MIN, POKE_MAX)}
jobs = queue.Queue()
LISTENER = None
ui_actions = queue.Queue()   # brain thread -> window ("minimize", "restore")
overheard = []               # things he said that weren't to her (context)


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    try:
        _crash.write(line + "\n")
        _crash.flush()
    except Exception:
        pass


# ---------------- Eyes ----------------
class Camera:
    """Keeps the newest webcam frame ready so grabbing a photo is instant."""

    def __init__(self):
        self.frame = None
        self.lock = threading.Lock()
        self.cap = None
        if USE_CAMERA:
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
            if not self.cap.isOpened():
                log("Couldn't open the webcam - running without vision for now.")
                self.cap = None
            else:
                threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
            time.sleep(0.08)

    def jpeg_b64(self):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
        return to_jpeg_b64(f) if f is not None else None


def to_jpeg_b64(frame, width=512):
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
    return base64.b64encode(buf).decode() if ok else None


def grab_screen():
    try:
        import mss
        with mss.mss() as sct:
            shot = np.array(sct.grab(sct.monitors[1]))[:, :, :3]
        return to_jpeg_b64(shot, width=900)
    except Exception as e:
        log(f"Couldn't capture screen: {e}")
        return None


# ---------------- Brain (streams text so she can start talking early) ----------------
_gemini_no_thinking = True  # turned off automatically if the model rejects it


def pick_gemini_model(client):
    names = []
    for m in client.models.list():
        acts = getattr(m, "supported_actions", None) or []
        if acts and "generateContent" not in acts:
            continue
        names.append(m.name.replace("models/", ""))
    bad = ("image", "tts", "live", "audio", "embedding", "thinking", "8b", "exp")
    ok = [n for n in names if "flash" in n and not any(b in n for b in bad)]
    lite = [n for n in ok if "lite" in n and "preview" not in n]       # fastest
    stable = [n for n in ok if "preview" not in n]
    for g in (lite, stable, ok, names):
        if g:
            return sorted(g, reverse=True)[0]
    raise RuntimeError("No Gemini models available for this key.")


def make_client():
    global GEMINI_MODEL
    if BRAIN == "gemini":
        from google import genai
        c = genai.Client(api_key=GEMINI_KEY)
        if not GEMINI_MODEL:
            GEMINI_MODEL = pick_gemini_model(c)
        log(f"Brain: Gemini {GEMINI_MODEL} (free tier)")
        return c
    if BRAIN == "claude":
        import anthropic
        log(f"Brain: Claude {CLAUDE_MODEL}")
        return anthropic.Anthropic(api_key=ANTHROPIC_KEY)
    log(f"Brain: Ollama {OLLAMA_MODEL} (offline - slower)")
    return None


def stream_gemini(client, history, user_text, images):
    global _gemini_no_thinking
    from google.genai import types
    contents = [types.Content(role="user" if h["role"] == "user" else "model",
                              parts=[types.Part.from_text(text=h["text"])]) for h in history]
    parts = []
    for label, b64 in images:
        parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type="image/jpeg"))
        parts.append(types.Part.from_text(text=label))
    parts.append(types.Part.from_text(text=user_text))
    contents.append(types.Content(role="user", parts=parts))

    def cfg(no_think):
        kw = dict(system_instruction=system_prompt(), temperature=1.05, max_output_tokens=400)
        if no_think:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)  # no "thinking" = much faster
        return types.GenerateContentConfig(**kw)

    try:
        stream = client.models.generate_content_stream(model=GEMINI_MODEL, contents=contents,
                                                       config=cfg(_gemini_no_thinking))
        for ch in stream:
            if ch.text:
                yield ch.text
    except Exception as e:
        net = any(w in str(e) for w in ("getaddrinfo", "ConnectError", "Connection", "timed out", "503", "UNAVAILABLE"))
        if net and not getattr(stream_gemini, "_retrying", False):   # brief Wi-Fi hiccup: wait and try once more
            log(f"(network hiccup - retrying: {str(e)[:60]})")
            stream_gemini._retrying = True
            try:
                time.sleep(2.0)
                yield from stream_gemini(client, history, user_text, images)
            finally:
                stream_gemini._retrying = False
            return
        if _gemini_no_thinking and ("think" in str(e).lower() or "INVALID_ARGUMENT" in str(e)):
            log("(this Gemini model doesn't take the speed setting - retrying without it)")
            _gemini_no_thinking = False
            yield from stream_gemini(client, history, user_text, images)
        else:
            raise


def stream_ollama(history, user_text, images):
    msgs = [{"role": "system", "content": system_prompt()}]
    msgs += [{"role": h["role"], "content": h["text"]} for h in history]
    msgs.append({"role": "user", "content": " ".join(l for l, _ in images) + "\n" + user_text,
                 "images": [b for _, b in images]})
    body = json.dumps({"model": OLLAMA_MODEL, "messages": msgs, "stream": True,
                       "keep_alive": "30m"}).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if line.strip():
                d = json.loads(line)
                t = d.get("message", {}).get("content", "")
                if t:
                    yield t


def stream_claude(client, history, user_text, images):
    content = []
    for label, b64 in images:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
        content.append({"type": "text", "text": label})
    content.append({"type": "text", "text": user_text})
    msgs = [{"role": h["role"], "content": h["text"]} for h in history] + [{"role": "user", "content": content}]
    with client.messages.stream(model=CLAUDE_MODEL, max_tokens=400, system=system_prompt(), messages=msgs) as s:
        for t in s.text_stream:
            yield t


def sentences(chunks, actions):
    """Turn streamed text into (mood, sentence) pieces as soon as each sentence is complete.
    Control tags like <sleep> are removed and collected into `actions`."""
    buf, mood = "", None
    for c in chunks:
        buf += c
        for a in ACTION_RE.findall(buf):
            actions.append(a.lower())
        buf = ACTION_RE.sub("", buf)
        for fact in REMEMBER_RE.findall(buf):
            actions.append("remember:" + fact.strip())
        buf = REMEMBER_RE.sub("", buf)
        if re.search(r"<\s*rem[^>]*$", buf):     # a remember tag is still arriving - wait for the rest
            continue
        if re.search(r"\[\s*skip\s*\]", buf, re.I):
            actions.append("skip")
            return
        if mood is None:
            m = re.match(r"\s*\[(\w+)\]\s*", buf)
            if m:
                mood = m.group(1).lower() if m.group(1).lower() in MOODS else "neutral"
                buf = buf[m.end():]
            elif len(buf) > 14 or not buf.lstrip().startswith("["):
                mood = "neutral"
            else:
                continue
        while True:
            m = re.search(r"[.!?…~]+[\"')\]]*\s", buf)
            if not m:
                break
            s = buf[:m.end()].strip()
            buf = buf[m.end():]
            if s:
                yield mood, s
    s = re.sub(r"^\s*\[\w+\]\s*", "", buf).strip()
    s = re.sub(r"<[^>]*$", "", s).strip()   # half-written tag at the very end
    if s:
        yield (mood or "neutral"), s


# ---------------- Voice ----------------
# how each feeling changes delivery: (speed, extra semitones, loudness)
KOKORO_MOOD = {
    "neutral": (1.0, 0.0, 1.0), "happy": (1.06, 0.4, 1.05), "excited": (1.13, 0.8, 1.12),
    "teasing": (1.03, 0.3, 1.0), "annoyed": (1.09, -0.6, 1.15), "sleepy": (0.82, -0.6, 0.85),
    "shy": (0.94, 0.5, 0.85), "sad": (0.86, -0.7, 0.85), "surprised": (1.1, 1.0, 1.1),
}
_kokoro = {"model": None, "voice": None, "status": "not loaded"}


def kokoro_ready():
    """Loads the natural voice (installs / downloads it the first time, in the background)."""
    if _kokoro["model"] is not None:
        return True
    if _kokoro["status"] in ("loading", "failed"):
        return False
    _kokoro["status"] = "loading"

    def setup():
        try:
            try:
                import kokoro_onnx  # noqa
            except ImportError:
                log("Installing the natural voice (one time)...")
                import subprocess
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kokoro-onnx", "soundfile"],
                               check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            os.makedirs(KOKORO_DIR, exist_ok=True)
            for name, url in KOKORO_FILES.items():
                p = os.path.join(KOKORO_DIR, name)
                if not os.path.exists(p):
                    log(f"Downloading her voice ({name}, one time - about 350 MB total)...")
                    urllib.request.urlretrieve(url, p + ".part")
                    os.replace(p + ".part", p)
            from kokoro_onnx import Kokoro
            k = Kokoro(os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx"), os.path.join(KOKORO_DIR, "voices-v1.0.bin"))
            if KOKORO_VOICE == "mix":
                v = 0.5 * k.get_voice_style("af_heart") + 0.5 * k.get_voice_style("af_bella")
            else:
                v = KOKORO_VOICE
            k.create("hi", voice=v, speed=1.0, lang="en-us")   # warm up
            _kokoro.update(model=k, voice=v, status="ready")
            log("Natural voice ready.")
        except Exception as e:
            _kokoro["status"] = "failed"
            log(f"Natural voice unavailable, using the standard voice ({e})")

    threading.Thread(target=setup, daemon=True, name="voice-setup").start()
    return False


def _kokoro_part(text, speed, semis, sr_hint=24000):
    k, v = _kokoro["model"], _kokoro["voice"]
    r = 2 ** (semis / 12.0)
    y, sr = k.create(text, voice=v, speed=max(0.5, min(2.0, speed / r)), lang="en-us")
    n = len(y)
    y = np.interp(np.arange(0, n, r), np.arange(n), y)   # raise pitch (speed was pre-compensated)
    return y.astype(np.float32), sr


SAY_AS = {}  # pronunciation fixes for TTS, e.g. {r"\bsiobhan\b": "Shiv-awn"}   # how to pronounce names when speaking


def say_as(text):
    for pat, rep_ in SAY_AS.items():
        text = re.sub(pat, rep_, text, flags=re.I)
    return text


def kokoro_say(text, mood, path):
    """Expressive line: mood-based speed/pitch/loudness, real pauses, giggles."""
    import soundfile as sf
    text = say_as(text)
    speed, semis, gain = KOKORO_MOOD.get(mood, KOKORO_MOOD["neutral"])
    base = KOKORO_PITCH + semis
    parts = re.split(r"(\[giggles?\]|\*giggles?\*|\(giggles?\))", text, flags=re.I)
    out, sr = [], 24000
    for part in parts:
        if not part or not part.strip():
            continue
        if re.fullmatch(r"\[giggles?\]|\*giggles?\*|\(giggles?\)", part.strip(), flags=re.I):
            y, sr = _kokoro_part(random.choice(["hehe", "hehehe", "heh hehe"]), 1.35, base + 2.5)
            out += [y * 0.8, np.zeros(int(sr * 0.08), np.float32)]
            continue
        t = re.sub(r"[*_#~]", "", part).strip()
        if not re.search(r"[A-Za-z]", t):
            continue
        y, sr = _kokoro_part(t, speed, base)
        out.append(y * gain)
        if t.endswith(("...", "…")):
            out.append(np.zeros(int(sr * 0.35), np.float32))     # let a trailing-off pause breathe
    if not out:
        raise ValueError("nothing to say")
    tail = 0.18 if mood in ("sad", "sleepy", "shy") else 0.08
    out.append(np.zeros(int(sr * tail), np.float32))
    y = np.concatenate(out)
    peak = float(np.max(np.abs(y))) or 1.0
    sf.write(path, np.clip(y / max(peak, 0.98) * 0.95, -1, 1), sr)

async def _tts(text, mood, path):
    r, p = MOOD_VOICE.get(mood, (0, 0))   # only tiny changes per mood, so she always sounds like herself
    r, p = r + VOICE_RATE, p + VOICE_PITCH
    try:
        await edge_tts.Communicate(text, VOICE, rate=f"{r:+d}%", pitch=f"{p:+d}Hz").save(path)
    except Exception:
        await edge_tts.Communicate(text, "en-US-JennyNeural", rate=f"{r:+d}%", pitch=f"{p:+d}Hz").save(path)


def speak_stream(pieces, on_first=None):
    """Synthesize sentence N+1 while sentence N is playing. Returns the full reply text."""
    audio_q = queue.Queue()
    said = []

    def synth():
        first = True
        try:
            for mood, s in pieces:
                if first:
                    state["mood"] = mood      # one expression per reply - no face jumping mid-sentence
                    if on_first:
                        on_first(mood)
                    first = False
                said.append(s)
                state["caption"] = " ".join(said)
                clean = re.sub(r"\[(?!giggle)\w+\]", "", s, flags=re.I)
                try:
                    if TTS_ENGINE == "kokoro" and kokoro_ready():
                        path = os.path.join(tempfile.gettempdir(), f"companion_{time.time_ns()}.wav")
                        kokoro_say(clean, mood, path)
                    else:
                        path = os.path.join(tempfile.gettempdir(), f"companion_{time.time_ns()}.mp3")
                        asyncio.run(_tts(say_as(re.sub(r"\[giggles?\]", "hehe", clean, flags=re.I)), mood, path))
                    audio_q.put(path)
                except Exception as e:
                    log(f"Voice failed: {e}")
        except Exception as e:
            log(f"Brain glitched: {e}")
            state["caption"] = "(my brain glitched... check the console)"
        audio_q.put(None)

    threading.Thread(target=synth, daemon=True).start()
    while True:
        path = audio_q.get()
        if path is None:
            break
        state["speaking"] = True
        state["status"] = "Speaking"
        state["voice_env"] = voice_envelope(path)
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        state["voice_t0"] = time.time()
        while pygame.mixer.music.get_busy():
            time.sleep(0.03)
        pygame.mixer.music.unload()
        try:
            os.remove(path)
        except OSError:
            pass
    state["speaking"] = False
    state["voice_env"] = None
    state["mute_until"] = time.time() + 1.4   # let her own echo die out before listening again
    state["spoke_at"] = time.time()
    return " ".join(said)


# ---------------- Ears: always listening (cuts your speech into sentences) ----------------
class Listener:
    BLOCK = 480  # 30 ms

    def __init__(self):
        self.floor, self.calib = None, []
        self.pre, self.buf = [], []
        self.talking, self.quiet = False, 0
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                     blocksize=self.BLOCK, callback=self.cb)
        self.stream.start()

    def reset(self):
        self.talking, self.buf, self.quiet = False, [], 0

    def cb(self, data, frames, t, status):
        x = data[:, 0].copy()
        if state["speaking"] or state["recording"] or time.time() < state["mute_until"]:
            self.reset()
            return
        rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
        if self.floor is None:
            self.calib.append(rms)
            if len(self.calib) >= 40:
                self.floor = float(np.median(self.calib))
            return
        thr = max(self.floor * 3.2, 0.008)
        if not self.talking:
            self.pre = (self.pre + [x])[-10:]
            if rms > thr:
                self.talking, self.buf, self.quiet = True, self.pre + [x], 0
                state["user_talking"] = True
            else:
                self.floor = 0.995 * self.floor + 0.005 * rms
            return
        self.buf.append(x)
        self.quiet = self.quiet + 1 if rms < thr * 0.7 else 0
        if self.quiet > 22 or len(self.buf) > 500:   # ~0.7 s of silence, or 15 s max
            audio = np.concatenate(self.buf)
            self.reset()
            state["user_talking"] = False
            if len(audio) > SAMPLE_RATE * 0.45:
                jobs.put(("heard", audio))


def poke_timer():
    """Every so often, lets her decide to say something on her own."""
    while True:
        time.sleep(10)
        now = time.time()
        if (now >= state["next_poke"] and not state["asleep"] and not state["dnd"]
                and not state["speaking"] and not state["recording"] and jobs.empty()):
            jobs.put(("poke", None))
            state["next_poke"] = now + 60 * random.uniform(POKE_MIN, POKE_MAX)


def push_back_poke():
    """Don't poke him right after a conversation."""
    state["next_poke"] = max(state["next_poke"], time.time() + 60 * POKE_MIN * 0.6)


def say(mood, line):
    state["mood"] = mood
    speak_stream(iter([(mood, line)]))
    state["caption"] = line


def voice_envelope(path, hop=0.04):
    """How loud her voice is every 40 ms (0..1). None if the file can't be read (then: always 'talking')."""
    try:
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        n = max(1, int(sr * hop))
        frames = len(y) // n
        env = np.sqrt((y[:frames * n].reshape(frames, n) ** 2).mean(axis=1))
        return env / (env.max() + 1e-6)
    except Exception:
        return None


def voice_level(now):
    env = state.get("voice_env")
    if env is None:
        return 1.0 if state["speaking"] else 0.0
    i = int((now - state.get("voice_t0", now)) / 0.04)
    return float(env[i]) if 0 <= i < len(env) else 0.0


# ---------------- Brain worker thread ----------------
def brain_worker(whisper, client, cam):
    history = list(MEMORY.get("history", []))[-HISTORY_TURNS * 2:]
    while True:
        kind, data = jobs.get()
        t0 = time.time()
        voice_note = ""
        if kind == "heard":
            # gather everything heard so far (if several sentences queued up, handle them together)
            clips = [data]
            while True:
                try:
                    k2, d2 = jobs.get_nowait()
                except queue.Empty:
                    break
                if k2 == "heard":
                    clips.append(d2)
                else:
                    jobs.put((k2, d2))
                    break
            texts = []
            for clip in clips:
                segs, _ = whisper.transcribe(clip, language="en", beam_size=1, without_timestamps=True,
                                             condition_on_previous_text=False)
                # drop what the speech model "imagines" in noise / echo
                segs = [x for x in segs if x.no_speech_prob < 0.55 and x.avg_logprob > -1.0]
                t = " ".join(x.text.strip() for x in segs).strip()
                filler = re.fullmatch(r"[\W_]*(okay|ok|yeah|yes|hmm+|uh+|um+|ah+|oh|bye|thank you|thanks)[\W_]*",
                                      t.lower())
                if filler and time.time() - state.get("spoke_at", 0) < 6:
                    log(f"(ignored '{t}' - probably her own echo)")
                    continue
                if len(t) > 1 and not re.fullmatch(r"[\W_]*(thank you|thanks for watching|you)?[\W_]*", t.lower()):
                    texts.append(t)
            if not texts:
                continue
            text = " ".join(texts)
            audio_all = np.concatenate(clips)
            dur = max(0.5, len(audio_all) / SAMPLE_RATE)
            rms = float(np.sqrt(np.mean(audio_all ** 2)))
            wps = len(text.split()) / dur
            cues = []
            cues.append("loud" if rms > 0.08 else "quiet" if rms < 0.02 else "")
            cues.append("fast" if wps > 3.3 else "slow" if wps < 1.6 else "")
            cues = [c for c in cues if c]
            voice_note = f" (his voice sounded {' and '.join(cues)})" if cues else ""
            log(f"Heard ({time.time() - t0:.1f}s): {text}{voice_note}")
        elif kind == "poke":
            if state["asleep"] or state["dnd"]:
                continue
            text = ("(Nobody said anything to you. You decide on your own to say something to him, unprompted. "
                    "He's probably studying or working - look at the webcam photo. One short sentence. "
                    "If it's better to stay quiet right now, reply with exactly [skip].)")
        elif kind == "audio":
            state["status"] = "Listening..."
            segs, _ = whisper.transcribe(data, language="en", beam_size=1, without_timestamps=True,
                                         condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segs).strip()
            log(f"Heard ({time.time() - t0:.1f}s): {text}")
            if not text:
                state["status"] = "Didn't catch that"
                continue
            state["convo_until"] = time.time() + CONVO_WINDOW
            push_back_poke()
        elif kind == "greet":
            text = "(He just opened you up. Greet him in character, based on what you see.)"
        else:
            text = data

        state["status"] = "Thinking..."
        images = []
        cam_b64 = cam.jpeg_b64() if cam else None
        if cam_b64:
            images.append(("(Live webcam view of him right now.)", cam_b64))
        if SHARE_SCREEN:
            sc = grab_screen()
            if sc:
                images.append(("(His screen right now.)", sc))
        ctx = ""
        if overheard:
            ctx = "(Things he said recently, not to you: " + " | ".join(overheard) + ")\n"
            overheard.clear()
        mode = "ASLEEP" if state["asleep"] else "awake, quiet mode" if state["dnd"] else "awake"
        since = time.time() - state["convo_until"] + CONVO_WINDOW
        recent = f", you last talked with him {int(since)}s ago" if since < 120 else ""
        if kind == "heard":
            what = f'You overheard: "{text}"{voice_note}'
        elif kind == "audio" or kind == "text":
            what = f"{USER_NAME} is talking directly to you: {text}"
        else:
            what = text
        user_text = f"[Time: {time.strftime('%I:%M %p')} | you are {mode}{recent}] {ctx}{what}"

        if BRAIN == "gemini":
            chunks = stream_gemini(client, history, user_text, images)
        elif BRAIN == "claude":
            chunks = stream_claude(client, history, user_text, images)
        else:
            chunks = stream_ollama(history, user_text, images)

        t1 = time.time()
        actions = []
        reply = speak_stream(sentences(chunks, actions),
                             on_first=lambda m: log(f"First words ready after {time.time() - t0:.1f}s"))
        if "skip" in actions and not reply:
            log(f"(she stayed quiet, {time.time() - t0:.1f}s)")
        else:
            log(f"{COMPANION_NAME}: {reply} {actions or ''}  (total {time.time() - t0:.1f}s)")
            state["convo_until"] = time.time() + CONVO_WINDOW
            push_back_poke()
        for act in actions:
            if act.startswith("remember:"):
                fact = act.split(":", 1)[1].strip()
                if fact and fact not in MEMORY["facts"]:
                    MEMORY["facts"].append(fact)
                    del MEMORY["facts"][:-80]
                    log(f"(remembered: {fact})")
                continue
            if act == "sleep":
                state["asleep"] = True
                state["convo_until"] = 0
                ui_actions.put("minimize")
            elif act == "wake":
                state["asleep"] = False
                ui_actions.put("restore")
            elif act == "quiet":
                state["dnd"] = True
            elif act == "talkative":
                state["dnd"] = False
            elif act == "show":
                ui_actions.put("restore")
            elif act == "hide":
                ui_actions.put("minimize")
        state["status"] = ("Do not disturb - she only answers to her name" if state["dnd"]
                           else "Listening... say my name" if ALWAYS_LISTEN else "Ready - click Talk")
        if reply or kind != "heard":
            history.append({"role": "user", "text": user_text})
            history.append({"role": "assistant", "text": f"[{state['mood']}] {reply}" if reply else "[skip]"})
            del history[:-HISTORY_TURNS * 2]
            MEMORY["history"] = history
            save_memory()


# ---------------- Floating window ----------------
BG = "#000000"
PANEL = "#171428"
ACC = "#8cf2ff"
PINK = "#ff9ccd"
FACE_BOX = (136, 110, 376, 420)  # face crop (in 512x640 art) for the bubble
try:  # a character pack can say where her face is
    with open(os.path.join(CHAR_DIR, "face_box.txt")) as _f:
        FACE_BOX = tuple(int(v) for v in _f.read().split()[:4])
except (OSError, ValueError):
    pass


class Frames:
    """Loads the character art and serves resized PIL images (cached)."""

    def __init__(self):
        self.raw, self.cache = {}, {}
        for m in MOODS:
            for f in ("idle", "talk", "blink"):
                p = os.path.join(CHAR_DIR, f"{m}_{f}.png")
                if os.path.exists(p):
                    self.raw[(m, f)] = Image.open(p).convert("RGB")
        for side in ("left", "right"):  # optional side views: left_idle.png / right_idle.png
            p = os.path.join(CHAR_DIR, f"{side}_idle.png")
            if os.path.exists(p):
                self.raw[(side, "idle")] = Image.open(p).convert("RGB")
        if not self.raw:
            sys.exit(f"No character images found in {CHAR_DIR}")
        # only animate a mouth / blink where the art really has a different frame
        self.anim = {}
        for (m, f), im in self.raw.items():
            idle = self.raw.get((m, "idle"))
            self.anim[(m, f)] = idle is not None and f != "idle" and im.tobytes() != idle.tobytes()

    def has_side(self, side):
        return (side, "idle") in self.raw

    def has(self, mood, frame):
        return self.anim.get((mood, frame), False)

    def get(self, mood, frame, w, h, crop=False):
        key = (mood, frame, w, h, crop)
        if key not in self.cache:
            img = (self.raw.get((mood, frame)) or self.raw.get((mood, "idle"))
                   or self.raw.get(("neutral", frame)) or self.raw[("neutral", "idle")])
            if crop:
                img = img.crop(FACE_BOX)
            iw, ih = img.size
            s = min(w / iw, h / ih)
            if len(self.cache) > 400:
                self.cache.clear()
            self.cache[key] = img.resize((max(1, int(iw * s)), max(1, int(ih * s))), Image.LANCZOS)
        return self.cache[key]


class Clips:
    """Plays short video clips of her (idle / talk / reactions) when a clips folder exists.
    File names start with what the clip is for:  idle_*.mp4, talk_*.mp4, sleep_*.mp4,
    and reactions named after a mood: happy_*.mp4, shy_*.mp4, teasing_*.mp4, annoyed_*.mp4, ..."""

    def __init__(self):
        self.by_kind = {}
        d = os.path.join(CHAR_DIR, "clips")
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                    kind = re.split(r"[_\-. ]", f.lower())[0]
                    self.by_kind.setdefault(kind, []).append(os.path.join(d, f))
        self.cap, self.kind, self.loop = None, None, False
        self.fps, self.next_t, self.frame, self.done = 24.0, 0.0, None, True
        self.last_path = None
        if self.by_kind:
            log("Video clips: " + ", ".join(f"{k}({len(v)})" for k, v in self.by_kind.items()))

    def available(self):
        return bool(self.by_kind.get("idle"))

    def has(self, kind):
        return bool(self.by_kind.get(kind))

    def play(self, kind, now):
        options = self.by_kind[kind]
        if len(options) > 1 and self.last_path in options:   # don't repeat the same clip twice in a row
            options = [p for p in options if p != self.last_path]
        path = random.choice(options)
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 24.0
        if not (5 <= self.fps <= 60):
            self.fps = 24.0
        self.kind, self.last_path, self.done, self.next_t = kind, path, False, now

    def get(self, now, advance=True):
        """Newest frame for this moment (PIL RGB), or None if nothing is playing.
        advance=False holds the current frame (used to pause her mouth between words)."""
        if self.cap is None or self.done:
            return self.frame
        if not advance:
            self.next_t = now + 1.0 / self.fps
            return self.frame
        steps = 0
        while now >= self.next_t and steps < 4:   # keep real-time speed, skip frames if we're slow
            ok, f = self.cap.read()
            if not ok:
                self.done = True
                break
            self.frame = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            self.next_t += 1.0 / self.fps
            steps += 1
        if now - self.next_t > 1.0:
            self.next_t = now
        return self.frame


KEY = "#010203"          # this exact colour is see-through (rounded corners, round bubble)
KEY_RGB = (1, 2, 3)


def find_coeffs(dst, src):
    """Perspective coefficients that map output quad `dst` back onto source quad `src`."""
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    A = np.array(m, dtype=float)
    B = np.array(src, dtype=float).reshape(8)
    return np.linalg.solve(A, B).tolist()


class Glass:
    """Draws iOS-style frosted glass buttons onto a PIL frame."""

    def __init__(self):
        self.cache = {}

    def _parts(self, r, icon):
        key = (r, icon)
        if key in self.cache:
            return self.cache[key]
        S = 4
        size = 2 * r
        mask = Image.new("L", (size * S, size * S), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, size * S - 1, size * S - 1), fill=255)
        mask = mask.resize((size, size), Image.LANCZOS)
        over = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        d.ellipse((S, S, size * S - S - 1, size * S - S - 1), outline=(255, 255, 255, 95), width=int(1.3 * S))
        c, w, col = size * S / 2, int(2 * S), (255, 255, 255, 235)
        k = r * S * 0.36
        if icon == "close":
            d.line((c - k, c - k, c + k, c + k), fill=col, width=w)
            d.line((c - k, c + k, c + k, c - k), fill=col, width=w)
        elif icon == "min":
            d.line((c - k, c, c + k, c), fill=col, width=w)
        elif icon == "full":
            g = k * 0.45
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                x, y = c + sx * k, c + sy * k
                d.line((x, y, x - sx * g, y), fill=col, width=w)
                d.line((x, y, x, y - sy * g), fill=col, width=w)
        elif icon == "chat":
            bw, bh = k * 1.25, k * 0.95
            d.rounded_rectangle((c - bw, c - bh, c + bw, c + bh * 0.75), radius=int(k * 0.55), outline=col, width=w)
            d.polygon([(c - bw * 0.45, c + bh * 0.7), (c - bw * 0.75, c + bh * 1.35), (c - bw * 0.05, c + bh * 0.72)],
                      fill=col)
        over = over.resize((size, size), Image.LANCZOS)
        self.cache[key] = (mask, over)
        return self.cache[key]

    def draw(self, img, cx, cy, r, icon, alpha):
        if alpha <= 0.02:
            return
        mask, over = self._parts(r, icon)
        box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
        region = img.crop(box).filter(ImageFilter.GaussianBlur(5))
        region = Image.blend(region, Image.new("RGB", region.size, (255, 255, 255)), 0.16)
        m = mask.point(lambda v: int(v * alpha))
        img.paste(region, box[:2], m)
        o = over.copy()
        o.putalpha(o.split()[3].point(lambda v: int(v * alpha)))
        base = img.crop(box).convert("RGBA")
        base.alpha_composite(o)
        img.paste(base.convert("RGB"), box[:2])


# How each emotion moves. All values are "targets"; springs make the motion smooth.
#   roll = head tilt (degrees), yaw = turn (-1 left .. 1 right), dy = up/down (fraction, + = down),
#   scale = lean in (>1) / back (<1), k = how quick and snappy she moves, sway/bob = idle motion.
BODY = {
    "neutral":   dict(roll=0.0, yaw=0.0, dy=0.0, scale=1.00, k=6, sway=0.8, sway_hz=0.16, bob=0.0, bob_hz=0, glance=(3, 9)),
    "happy":     dict(roll=3.0, yaw=0.15, dy=-0.008, scale=1.012, k=8, sway=1.4, sway_hz=0.3, bob=0.004, bob_hz=1.7, glance=(4, 9)),
    "excited":   dict(roll=2.0, yaw=0.0, dy=-0.015, scale=1.03, k=11, sway=1.8, sway_hz=0.45, bob=0.01, bob_hz=2.4, glance=(5, 10)),
    "teasing":   dict(roll=4.5, yaw=0.3, dy=-0.004, scale=1.03, k=7, sway=1.0, sway_hz=0.2, bob=0.0, bob_hz=0, glance=(4, 8)),
    "annoyed":   dict(roll=-2.0, yaw=0.45, dy=-0.012, scale=0.995, k=9, sway=0.5, sway_hz=0.12, bob=0.0, bob_hz=0, glance=(6, 12)),
    "shy":       dict(roll=6.0, yaw=0.75, dy=0.018, scale=0.99, k=4, sway=1.2, sway_hz=0.22, bob=0.0, bob_hz=0, glance=(2, 5)),
    "sad":       dict(roll=2.5, yaw=0.2, dy=0.028, scale=0.985, k=3, sway=0.7, sway_hz=0.1, bob=0.0, bob_hz=0, glance=(6, 12)),
    "sleepy":    dict(roll=6.5, yaw=0.15, dy=0.025, scale=0.99, k=2.2, sway=2.0, sway_hz=0.08, bob=0.0, bob_hz=0, glance=(8, 14)),
    "surprised": dict(roll=0.0, yaw=0.0, dy=-0.02, scale=0.965, k=16, sway=0.3, sway_hz=0.2, bob=0.0, bob_hz=0, glance=(6, 12)),
}


class Body:
    """Gives her human-like, slightly random body language for each emotion."""
    KEYS = ("roll", "yaw", "dy", "scale")

    def __init__(self):
        self.pose = {"roll": 0.0, "yaw": 0.0, "dy": 0.0, "scale": 1.0}
        self.vel = {k: 0.0 for k in self.KEYS}
        self.target = dict(self.pose)
        self.mood = None
        self.side = 1                      # which way she tilts / looks this time
        self.k = 6
        self.events = []                   # scheduled (time, targets) - little gestures
        self.next_gesture = time.time() + 4
        self.amp = 1.0

    def set_mood(self, mood, now):
        if mood == self.mood:
            return
        self.mood = mood
        b = BODY.get(mood, BODY["neutral"])
        self.side = random.choice([-1, 1])
        self.amp = random.uniform(0.7, 1.25)          # never quite the same twice
        self.k = b["k"] * random.uniform(0.85, 1.15)
        self.events = []
        base = self.base(b)
        # entry gesture: how she reacts the moment the feeling hits
        if mood == "shy":       # look away + tilt, then peek back
            self.at(now, roll=self.side * 9 * self.amp, yaw=self.side * 0.95, dy=0.03)
            self.at(now + random.uniform(1.4, 2.6), **base)
        elif mood == "surprised":  # jolt back, then settle
            self.at(now, scale=0.94, dy=-0.035, roll=self.side * 1.5)
            self.at(now + 0.7, **base)
        elif mood == "annoyed":    # turn away with a huff, then side-eye back
            self.at(now, yaw=self.side * 0.9, roll=-self.side * 3, dy=-0.02)
            self.at(now + random.uniform(1.0, 1.8), **base)
        elif mood in ("happy", "excited"):  # little hop
            self.at(now, dy=-0.035 * self.amp, scale=b["scale"] + 0.015)
            self.at(now + 0.35, **base)
        elif mood == "teasing":    # lean in with a tilt
            self.at(now, scale=1.05, roll=self.side * 6, yaw=self.side * 0.35)
            self.at(now + 1.2, **base)
        elif mood == "sad":        # head drops slowly
            self.at(now, dy=0.04, roll=self.side * 3)
            self.at(now + 2.5, **base)
        else:
            self.at(now, **base)
        self.next_gesture = now + random.uniform(*b["glance"])

    def base(self, b):
        return dict(roll=self.side * b["roll"] * self.amp, yaw=self.side * b["yaw"] * self.amp,
                    dy=b["dy"] * self.amp, scale=b["scale"])

    def at(self, t, **targets):
        self.events.append((t, targets))
        self.events.sort(key=lambda e: e[0])

    def idle_gesture(self, now, speaking, listening):
        """Random small human things: glances, tilts, a nod, a look away."""
        b = BODY.get(self.mood, BODY["neutral"])
        base = self.base(b)
        r = random.random()
        if speaking:   # while talking: mostly face him, small emphasis tilts
            g = dict(base, yaw=base["yaw"] * 0.3 + random.uniform(-0.15, 0.15),
                     roll=base["roll"] + random.uniform(-2.5, 2.5))
        elif listening:  # he's talking: face him, lean in a little, curious tilt
            g = dict(base, yaw=0.0, scale=base["scale"] + 0.02, roll=random.choice([-1, 1]) * random.uniform(1.5, 4))
        elif r < 0.35:   # glance to a side
            g = dict(base, yaw=random.choice([-1, 1]) * random.uniform(0.5, 1.0))
        elif r < 0.55:   # change tilt
            g = dict(base, roll=base["roll"] + random.uniform(-4, 4))
        elif r < 0.65 and self.mood in ("neutral", "sleepy", "happy"):  # tiny nod
            self.at(now, **dict(base, dy=base["dy"] + 0.02))
            self.at(now + 0.35, **base)
            g = None
        elif r < 0.72 and self.mood == "shy":  # looks away again
            g = dict(base, yaw=-self.side * 0.9, roll=self.side * 8)
        else:            # back to her resting pose for this mood
            g = base
        if g:
            self.at(now, **g)
            if g is not base:
                self.at(now + random.uniform(1.2, 3.0), **base)
        lo, hi = b["glance"]
        self.next_gesture = now + random.uniform(lo, hi) * (0.6 if speaking or listening else 1.0)

    def step(self, now, dt, speaking, listening):
        while self.events and self.events[0][0] <= now:
            _, tg = self.events.pop(0)
            self.target.update(tg)
        if now > self.next_gesture:
            self.idle_gesture(now, speaking, listening)
        b = BODY.get(self.mood, BODY["neutral"])
        k = self.k * (1.4 if listening else 1.0)
        LIM = {"roll": (-16, 16), "yaw": (-1.2, 1.2), "dy": (-0.08, 0.08), "scale": (0.9, 1.1)}
        n = max(1, int(math.ceil(dt / 0.004)))   # small sub-steps keep the springs stable
        h = dt / n
        for key in self.KEYS:  # critically-damped springs: smooth, natural, no jitter
            x, v, tgt = self.pose[key], self.vel[key], self.target[key]
            for _ in range(n):
                v += ((tgt - x) * k * k - v * 2 * k) * h
                x += v * h
            lo, hi = LIM[key]
            if not math.isfinite(x) or not math.isfinite(v):
                x, v = (1.0 if key == "scale" else 0.0), 0.0
            self.pose[key], self.vel[key] = min(hi, max(lo, x)), v
        p = dict(self.pose)
        # continuous life: sway + breathing + bounce
        p["roll"] += b["sway"] * math.sin(now * 2 * math.pi * b["sway_hz"] + 1.3)
        p["yaw"] += 0.08 * math.sin(now * 2 * math.pi * b["sway_hz"] * 0.7)
        if b["bob"] and speaking:
            p["dy"] -= abs(math.sin(now * math.pi * b["bob_hz"])) * b["bob"]
        if self.mood == "sleepy":  # slow drowsy head-dip every few seconds
            p["dy"] += 0.012 * max(0.0, math.sin(now * 2 * math.pi / 6.5)) ** 3
        p["breath"] = (0.009 if self.mood == "sleepy" else 0.006) * math.sin(now * 2 * math.pi / (5.5 if self.mood == "sleepy" else 4.2))
        return p


class CompanionWindow:
    def __init__(self, root):
        self.root = root
        self.frames = Frames()
        self.clips = Clips()
        self.clip_mood = None
        self.glass = Glass()
        self.mode = "normal"
        self.recording = False

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=KEY)
        try:
            root.attributes("-transparentcolor", KEY)
        except tk.TclError:
            pass
        self.sw, self.sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.normal_w, self.normal_h = 300, 375
        self.normal_pos = (self.sw - self.normal_w - 24, self.sh - self.normal_h - 70)

        self.canvas = tk.Canvas(root, bg=KEY, highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self.img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        root.bind("<Enter>", lambda e: self.set_hover(True))
        root.bind("<Leave>", lambda e: self.root.after(200, self.check_leave))

        self.entry = tk.Entry(root, bg="#1d1d24", fg="white", insertbackground="white", relief="flat",
                              font=("Segoe UI", 10), highlightthickness=1, highlightcolor="#5a5a6a",
                              highlightbackground="#3a3a46")
        self.entry.bind("<Return>", self.send_text)
        self.entry.bind("<Escape>", lambda e: self.hide_chat())
        self.chat_open = False

        self.hovering, self.hover_a = False, 0.0
        self.buttons = {}
        self.last_t = time.time()
        self.next_blink = time.time() + 3
        self.blink_start = 0.0
        self.talk_level, self.phase, self.syll = 0.0, 0.0, 4.5
        self.body = Body()
        self.shown_mood, self.last_img, self.fade_from, self.fade_start = None, None, None, 0.0
        self.mask_cache = {}
        self.photo = None
        self.apply_geometry()
        self.animate()

    # ---- hover / chat
    def set_hover(self, v):
        self.hovering = v

    def check_leave(self):
        x, y = self.root.winfo_pointerxy()
        rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
        inside = rx <= x < rx + self.root.winfo_width() and ry <= y < ry + self.root.winfo_height()
        self.hovering = inside or self.chat_open

    def open_chat(self):
        if self.chat_open:
            self.hide_chat()
            return
        self.chat_open = True
        self.entry.place(relx=0.06, rely=1.0, y=-14, anchor="sw", relwidth=0.70, height=30)
        self.entry.lift()
        self.root.after(30, self.entry.focus_force)

    def hide_chat(self):
        self.chat_open = False
        self.entry.place_forget()
        self.check_leave()

    def send_text(self, e=None):
        t = self.entry.get().strip()
        if t:
            self.entry.delete(0, "end")
            jobs.put(("text", t))
        self.hide_chat()

    # ---- window modes
    def apply_geometry(self):
        if self.mode == "full":
            self.root.geometry(f"{self.sw}x{self.sh}+0+0")
        elif self.mode == "bubble":
            x, y = self.normal_pos
            self.root.geometry(f"96x96+{x + self.normal_w - 96}+{y + self.normal_h - 96}")
        else:
            x, y = self.normal_pos
            self.root.geometry(f"{self.normal_w}x{self.normal_h}+{x}+{y}")

    def minimize(self):
        self.hide_chat()
        self.mode = "bubble"
        self.apply_geometry()

    def restore(self):
        self.mode = "normal"
        self.apply_geometry()

    def toggle_full(self):
        self.mode = "normal" if self.mode == "full" else "full"
        self.apply_geometry()

    def quit(self):
        self.root.destroy()
        os._exit(0)

    # ---- mouse: buttons, dragging
    def hit(self, x, y):
        if self.hover_a < 0.4 or self.mode == "bubble":
            return None
        for name, (cx, cy, r) in self.buttons.items():
            if (x - cx) ** 2 + (y - cy) ** 2 <= (r + 3) ** 2:
                return name
        return None

    def press(self, e):
        self.pressed = self.hit(e.x, e.y)
        self.drag_from = (e.x_root, e.y_root, self.root.winfo_x(), self.root.winfo_y())
        self.dragged = False

    def drag(self, e):
        if self.pressed or self.mode == "full":
            return
        x0, y0, wx, wy = self.drag_from
        dx, dy = e.x_root - x0, e.y_root - y0
        if abs(dx) + abs(dy) > 4:
            self.dragged = True
        nx, ny = wx + dx, wy + dy
        self.root.geometry(f"+{nx}+{ny}")
        if self.mode == "normal":
            self.normal_pos = (nx, ny)
        else:
            self.normal_pos = (nx - self.normal_w + 96, ny - self.normal_h + 96)

    def release(self, e):
        if self.pressed and self.hit(e.x, e.y) == self.pressed:
            {"close": self.quit, "full": self.toggle_full, "min": self.minimize, "chat": self.open_chat}[self.pressed]()
        elif self.mode == "bubble" and not self.dragged:
            self.restore()
        self.pressed = None

    # ---- shape masks (rounded window, round bubble)
    def shape_mask(self, w, h, round_bubble):
        key = (w, h, round_bubble)
        if key not in self.mask_cache:
            m = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(m)
            if round_bubble:
                d.ellipse((0, 0, w - 1, h - 1), fill=255)
            elif self.mode == "full":
                d.rectangle((0, 0, w, h), fill=255)
            else:
                d.rounded_rectangle((0, 0, w - 1, h - 1), radius=22, fill=255)
            self.mask_cache[key] = m
        return self.mask_cache[key]

    # ---- slight 3D: perspective turn + breathing
    def pose(self, img, p):
        """Head tilt (around her neck), lean in/out and up/down, then the 3D turn."""
        w, h = img.size
        th = math.radians(p["roll"])
        s = p["scale"] * (1 + p["breath"] * 0.5)
        cx, cy = w / 2, h * 0.88
        tx, ty = 0.0, p["dy"] * h
        ca, sa = math.cos(th), math.sin(th)
        a, b_, d, e = ca / s, sa / s, -sa / s, ca / s
        c = cx - a * (cx + tx) - b_ * (cy + ty)
        f = cy - d * (cx + tx) - e * (cy + ty)
        img = img.transform((w, h), Image.AFFINE, (a, b_, c, d, e, f), Image.BICUBIC, fillcolor=(0, 0, 0))
        return self.turn(img, max(-1.0, min(1.0, p["yaw"])), p["breath"])

    def turn(self, img, yaw, breath):
        w, h = img.size
        a = abs(yaw) * 0.05
        top = -breath * h
        if yaw >= 0:
            dst = [(0, top), (w - w * a * 0.6, h * a * 0.5 + top), (w - w * a * 0.6, h - h * a * 0.5), (0, h)]
        else:
            dst = [(w * a * 0.6, h * a * 0.5 + top), (w, top), (w, h), (w * a * 0.6, h - h * a * 0.5)]
        shift = (w * a * 0.3) * (1 if yaw >= 0 else -1)
        dst = [(x + shift, y) for x, y in dst]
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        return img.transform((w, h), Image.PERSPECTIVE, find_coeffs(dst, src), Image.BICUBIC, fillcolor=(0, 0, 0))

    # ---- animation loop
    def animate(self):
        now = time.time()
        dt = min(0.1, now - self.last_t)
        self.last_t = now
        while not ui_actions.empty():
            a = ui_actions.get()
            if a == "minimize" and self.mode != "bubble":
                self.minimize()
            elif a == "restore" and self.mode == "bubble":
                self.restore()

        mood = state["mood"]
        if state["asleep"] and not state["speaking"]:
            mood = "sleepy"
        if mood not in MOODS:
            mood = "neutral"

        W, H = max(self.root.winfo_width(), 60), max(self.root.winfo_height(), 60)
        bubble = self.mode == "bubble"
        if bubble:
            W = H = 96

        # mouth
        if state["speaking"] and self.frames.has(mood, "talk"):
            self.phase += dt * 2 * math.pi * self.syll
            if self.phase > 2 * math.pi:
                self.phase -= 2 * math.pi
                self.syll = random.uniform(3.2, 5.5)
            target = max(0.0, math.sin(self.phase)) ** 0.7
            if state.get("voice_env") is not None:        # follow her real voice: open on sound, close in pauses
                target = min(1.0, voice_level(now) * 1.6) * (0.55 + 0.45 * target)
            self.talk_level += (target - self.talk_level) * min(1.0, dt * 25)
        else:
            self.talk_level = max(0.0, self.talk_level - dt * 6)
        # blink
        if not state["speaking"] and now > self.next_blink and self.frames.has(mood, "blink"):
            self.blink_start = now
            self.next_blink = now + random.uniform(2.5, 6.0)
        bt = (now - self.blink_start) / 0.18
        blink = (1 - abs(2 * bt - 1)) if 0 <= bt <= 1 else 0.0
        # body language for the current feeling
        self.body.set_mood(mood if not state["asleep"] else "sleepy", now)
        pose = self.body.step(now, dt, state["speaking"], state.get("user_talking", False))
        yaw = pose["yaw"]

        if self.clips.available():
            img = self.clip_picture(now, mood, W, H, bubble)
            return self.present(img, now, dt, W, H, bubble)
        # only some reaction clips so far: play them when that feeling hits, otherwise animate the stills
        if self.clips.by_kind and not bubble:
            if mood != self.clip_mood:
                self.clip_mood = mood
                if mood != "neutral" and self.clips.has(mood) and not state["asleep"]:
                    self.clips.play(mood, now)
            if self.clips.cap is not None and not self.clips.done and self.clips.kind == mood:
                f = self.clips.get(now)
                if f is not None:
                    iw, ih = f.size
                    sc = min(W / iw, H / ih)
                    img = f.resize((max(1, int(iw * sc)), max(1, int(ih * sc))), Image.BILINEAR)
                    self.last_img = img
                    return self.present(img, now, dt, W, H, bubble)

        # character picture
        if bubble:
            cw, ch, crop = 96, 96, True
        else:
            cw, ch, crop = W, H, False
        img = self.frames.get(mood, "idle", cw, ch, crop)
        if self.talk_level > 0.03:
            img = Image.blend(img, self.frames.get(mood, "talk", cw, ch, crop), self.talk_level)
        if blink > 0.03:
            img = Image.blend(img, self.frames.get(mood, "blink", cw, ch, crop), min(1.0, blink * 1.3))
        side = "right" if yaw > 0 else "left"
        # real side views only for her calm face (blending two different expressions would ghost)
        if not crop and mood == "neutral" and self.frames.has_side(side):
            amt = max(0.0, min(1.0, (abs(yaw) - 0.35) / 0.45)) * (1 - self.talk_level)
            if amt > 0.02:
                img = Image.blend(img, self.frames.get(side, "idle", cw, ch, crop), amt)
        if mood != self.shown_mood:
            if self.last_img is not None and self.last_img.size == img.size:
                self.fade_from, self.fade_start = self.last_img, now
            self.shown_mood = mood
        if self.fade_from is not None:
            f = (now - self.fade_start) / 0.4
            if f >= 1 or self.fade_from.size != img.size:
                self.fade_from = None
            else:
                img = Image.blend(self.fade_from, img, f * f * (3 - 2 * f))
        self.last_img = img
        if self.mode == "normal":
            img = self.pose(img, pose)

        return self.present(img, now, dt, W, H, bubble)

    def clip_picture(self, now, mood, W, H, bubble):
        c = self.clips
        speaking = state["speaking"]
        if speaking:
            self.talk_hold = now + 1.5          # stay in the talking clip through short pauses
        talking = now < getattr(self, "talk_hold", 0)
        want = ("sleep" if c.has("sleep") else "idle") if state["asleep"] and not talking else \
               ("talk" if talking and c.has("talk") else "idle")
        reacting = c.kind not in ("idle", "talk", "sleep") and not c.done
        # a new feeling -> maybe show it AFTER she's done talking (never as an opening grin)
        if mood != self.clip_mood:
            self.clip_mood = mood
            if mood != "neutral" and c.has(mood) and random.random() < 0.45:
                self.pending_reaction = (mood, now + 8)
        pend = getattr(self, "pending_reaction", None)
        if pend and not talking and not state["asleep"]:
            self.pending_reaction = None
            if now < pend[1] and now - getattr(self, "last_reaction", 0) > 60:
                self.last_reaction = now
                self.start_clip(pend[0], now)
                reacting = True
        if not reacting and (c.done or c.kind != want):
            self.start_clip(want, now, fade=(c.kind != want))   # a loop restarting needs no fade
        advance = True
        if c.kind == "talk":
            advance = voice_level(now) > 0.12 or (speaking and state.get("voice_env") is None)
        img = c.get(now, advance)
        if img is None:
            img = self.frames.get("neutral", "idle", W, H)
        if bubble:
            iw, ih = img.size
            img = img.crop((int(FACE_BOX[0] / 512 * iw), int(FACE_BOX[1] / 640 * ih),
                            int(FACE_BOX[2] / 512 * iw), int(FACE_BOX[3] / 640 * ih)))
        iw, ih = img.size
        sc = min(W / iw, H / ih)
        img = img.resize((max(1, int(iw * sc)), max(1, int(ih * sc))), Image.BILINEAR)
        # smooth cut between clips
        if self.fade_from is not None:
            f = (now - self.fade_start) / 0.7
            if f >= 1 or self.fade_from.size != img.size:
                self.fade_from = None
            else:
                img = Image.blend(self.fade_from, img, f * f * (3 - 2 * f))
        self.last_img = img
        return img

    def start_clip(self, kind, now, fade=True):
        if fade and self.last_img is not None:
            self.fade_from, self.fade_start = self.last_img, now
        self.clips.play(kind, now)

    def present(self, img, now, dt, W, H, bubble):
        # put her on a black frame the size of the window
        frame = Image.new("RGB", (W, H), (0, 0, 0))
        frame.paste(img, ((W - img.size[0]) // 2, (H - img.size[1]) // 2))

        # glass buttons
        target = 1.0 if (self.hovering or self.chat_open) and not bubble else 0.0
        self.hover_a += (target - self.hover_a) * min(1.0, dt * 10)
        self.buttons = {}
        if not bubble:
            r = 13
            self.buttons = {"close": (W - 22, 22, r), "full": (W - 54, 22, r), "min": (W - 86, 22, r),
                            "chat": (W - 30, H - 30, 18)}
            for name, (cx, cy, rr) in self.buttons.items():
                self.glass.draw(frame, cx, cy, rr, name, self.hover_a)

        # rounded corners / round bubble: outside becomes see-through
        mask = self.shape_mask(W, H, bubble)
        out = Image.new("RGB", (W, H), KEY_RGB)
        out.paste(frame, (0, 0), mask)
        if bubble:
            ImageDraw.Draw(out).ellipse((1, 1, W - 2, H - 2), outline=(60, 60, 70), width=2)

        self.photo = ImageTk.PhotoImage(out)
        self.canvas.itemconfigure(self.img_id, image=self.photo)
        self.root.after(66 if self.mode == "full" else 40, self.animate)


def main():
    log("Waking up...")
    if BRAIN == "ollama":
        try:
            urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=5)
        except Exception:
            sys.exit("No GEMINI_API_KEY in .env and Ollama isn't running.")
    client = make_client()
    pygame.mixer.init()
    root = tk.Tk()
    root.title(COMPANION_NAME)
    root.report_callback_exception = lambda t, e, tb: _log_exc("window", t, e, tb)
    win = CompanionWindow(root)

    def boot():
        if TTS_ENGINE == "kokoro":
            kokoro_ready()
        whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8", cpu_threads=4)
        cam = Camera()
        time.sleep(0.6)  # let the camera warm up
        if ALWAYS_LISTEN:
            try:
                global LISTENER
                LISTENER = Listener()   # keep a reference! (if it gets garbage-collected the mic driver crashes)
                log("Always listening - say my name to talk to her.")
            except Exception as e:
                log(f"Couldn't open the mic for always-listening: {e}")
        threading.Thread(target=poke_timer, daemon=True).start()
        state["status"] = "Listening... say my name" if ALWAYS_LISTEN else "Ready - click Talk"
        jobs.put(("greet", None))
        brain_worker(whisper, client, cam)

    threading.Thread(target=boot, daemon=True, name="brain").start()

    me = os.path.abspath(__file__)
    mtime = os.path.getmtime(me)

    def watch_for_update():
        try:
            if os.path.getmtime(me) != mtime:
                log("companion.py was updated - restarting with the new version...")
                import subprocess
                time.sleep(1.0)
                subprocess.Popen([sys.executable, me], cwd=HERE,
                                 creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
                os._exit(0)
        except OSError:
            pass
        root.after(3000, watch_for_update)

    root.after(3000, watch_for_update)
    root.mainloop()
    log("Window closed - exiting.")


if __name__ == "__main__":
    main()
