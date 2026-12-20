import os, sys, time, threading
from dotenv import load_dotenv
load_dotenv()
step = sys.argv[1]
from google import genai
from google.genai import types
c = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
names = [m.name for m in c.models.list() if "flash" in m.name and "lite" in m.name and "image" not in m.name]
model = sorted(names, reverse=True)[0].replace("models/", "")
print("model", model, flush=True)
def call(stream):
    cfg = types.GenerateContentConfig(max_output_tokens=50)
    if stream:
        return "".join(ch.text or "" for ch in c.models.generate_content_stream(model=model, contents="say hi", config=cfg))
    return c.models.generate_content(model=model, contents="say hi", config=cfg).text
if step == "plain":
    print("OK plain:", call(False), flush=True)
elif step == "stream":
    print("OK stream:", call(True), flush=True)
elif step == "thread":
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", call(True))); t.start(); t.join()
    print("OK thread:", out.get("r"), flush=True)
elif step == "thinking":
    try:
        r = c.models.generate_content(model=model, contents="say hi",
            config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=0)))
        print("OK thinking0:", r.text, flush=True)
    except Exception as e:
        print("ERR thinking0:", str(e)[:150], flush=True)
elif step == "cv2":
    import cv2
    print("OK cv2 import + call:", call(True), flush=True)
elif step == "cam":
    import cv2, base64
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    fr = {}
    def loop():
        while True:
            ok, f = cap.read()
            if ok: fr["f"] = f
            time.sleep(0.08)
    threading.Thread(target=loop, daemon=True).start(); time.sleep(1.5)
    ok, buf = cv2.imencode(".jpg", fr["f"]) if "f" in fr else (False, None)
    print("camera frame:", ok, flush=True)
    parts = [types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")] if ok else []
    def go():
        r = "".join(ch.text or "" for ch in c.models.generate_content_stream(model=model,
            contents=[types.Content(role="user", parts=parts + [types.Part.from_text(text="what do you see? 5 words")])]))
        print("OK cam call:", r, flush=True)
    t = threading.Thread(target=go); t.start(); t.join()
elif step == "audio":
    import sounddevice as sd, pygame, numpy as np
    pygame.mixer.init()
    st = sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=480, callback=lambda d, f, t, s: None); st.start()
    t = threading.Thread(target=lambda: print("OK audio call:", call(True), flush=True)); t.start(); t.join()
elif step == "whisper":
    from faster_whisper import WhisperModel
    w = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)
    t = threading.Thread(target=lambda: print("OK whisper call:", call(True), flush=True)); t.start(); t.join()
elif step == "pil":
    import PIL, math, random
    from PIL import Image
    print("pillow", PIL.__version__, flush=True)
    img = Image.new("RGB", (300, 375), (120, 80, 60))
    for i in range(3000):
        a = random.uniform(-1, 1) * 0.05
        dst = [(0, 0), (300 - 300*a, 375*a*.5), (300 - 300*a, 375 - 375*a*.5), (0, 375)]
        img2 = img.transform((300, 375), Image.AFFINE, (1, 0.01, 0, -0.01, 1, 0), Image.BICUBIC, fillcolor=(0, 0, 0))
        img3 = img2.transform((300, 375), Image.PERSPECTIVE, (1, 0.001*a, 0, 0, 1, 0, 0.0001*a, 0), Image.BICUBIC, fillcolor=(0, 0, 0))
        if i % 1000 == 0: print("pil ok", i, flush=True)
    print("OK pil", flush=True)
elif step == "tk":
    import tkinter as tk
    root = tk.Tk(); out = {}
    def work():
        for i in range(3):
            out[i] = call(True); print("OK tk call", i, out[i][:30], flush=True)
        root.after(0, root.destroy)
    threading.Thread(target=work, daemon=True).start()
    root.after(60000, root.destroy); root.mainloop()
    print("OK tk done", flush=True)
