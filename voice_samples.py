"""Plays a few natural English voices so you can pick the companion's voice."""
import os, time, asyncio
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import edge_tts, pygame
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "voice_samples"); os.makedirs(OUT, exist_ok=True)
LINE = "Hey you. Still studying this late? Okay fine, I'm proud of you... but drink some water, dummy."
VOICES = [
    ("1", "en-US-AvaMultilingualNeural", "+5Hz", "+3%"),
    ("2", "en-US-EmmaMultilingualNeural", "+6Hz", "+3%"),
    ("3", "en-US-AriaNeural", "+8Hz", "+4%"),
    ("4", "en-US-MichelleNeural", "+8Hz", "+3%"),
    ("5", "en-US-JennyNeural", "+8Hz", "+3%"),
]
pygame.mixer.init()
for num, v, pitch, rate in VOICES:
    path = os.path.join(OUT, f"voice {num} - {v}.mp3")
    try:
        if not os.path.exists(path):
            asyncio.run(edge_tts.Communicate(LINE, v, pitch=pitch, rate=rate).save(path))
        print(f"Playing voice {num}: {v}", flush=True)
        pygame.mixer.music.load(path); pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        pygame.mixer.music.unload()
        time.sleep(0.8)
    except Exception as e:
        print(f"voice {num} ({v}) failed: {e}", flush=True)
print("\nDone. Tell Claude which number you liked (they're also saved in the voice_samples folder).")
