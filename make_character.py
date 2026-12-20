"""
Turns reference.png into the companion's anime character (all moods + talking + blinking frames)
using Google's image AI with the GEMINI_API_KEY from .env.
Results go into character_new/. Safe to re-run: frames that already exist are skipped.
"""
import os
import io
import sys
import time

from dotenv import load_dotenv
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
load_dotenv()

from google import genai
from google.genai import types

LOG = open("make_character.log", "a", encoding="utf-8")


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


KEY = os.getenv("GEMINI_API_KEY", "").strip()
if not KEY:
    log("ERROR: no GEMINI_API_KEY in .env")
    sys.exit(1)
client = genai.Client(api_key=KEY)
OUT = "character_new"
os.makedirs(OUT, exist_ok=True)
W, H = 512, 640

MODELS = [m for m in [os.getenv("IMAGE_MODEL", "").strip()] if m] or [
    "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image", "gemini-2.5-flash-image",
    "gemini-3-pro-image", "gemini-3.1-flash-image-preview", "gemini-2.5-flash-image-preview"]

BASE_PROMPT = """Turn the person in this photo into an anime character portrait, in a polished modern anime
illustration style: semi-realistic glossy anime, soft cel shading, large detailed expressive eyes with light
reflections, smooth skin, soft bloom and glow - like a high-quality anime key visual or a Live2D VTuber model.
Keep her recognisable features: warm brown skin, long dark wavy hair, black baseball cap worn backwards,
sharp black winged eyeliner, small nose ring, small hoop earrings, dark lipstick, black fitted t-shirt,
small silver heart pendant necklace.
Composition: head-and-shoulders portrait, centered, facing the viewer and looking straight into the camera,
arms down and out of frame, calm neutral expression, mouth closed. Background: dark cozy room at night with
soft purple and pink neon glow and bokeh. Vertical portrait image. No text, no watermark, no border."""

KEEP = ("Use the exact same character, art style, outfit, hair, framing, camera angle, background and lighting "
        "as this image. ")
MOODS = {
    "happy": "a warm, happy smile with eyes slightly curved",
    "teasing": "a smug, teasing smirk, one eyebrow raised, playful mischievous look",
    "annoyed": "an annoyed pout, furrowed brows, slightly narrowed eyes",
    "sleepy": "sleepy, droopy half-closed eyes, relaxed tired face",
    "shy": "shy and flustered, blushing cheeks, eyes glancing slightly to the side",
    "excited": "excited and delighted, wide sparkling eyes and a big open smile",
    "sad": "sad, eyebrows tilted up, slightly teary eyes, small frown",
}
TALK = KEEP + "Change ONLY her mouth: slightly open, as if in the middle of saying a word. Everything else identical."
BLINK = KEEP + "Change ONLY her eyes: fully closed, as in the middle of a blink. Everything else identical."

working_model = None


def discover_models():
    found = []
    try:
        for m in client.models.list():
            n = m.name.replace("models/", "")
            if "image" in n and "imagen" not in n:
                found.append(n)
    except Exception as e:
        log(f"(couldn't list models: {e})")
    log(f"Image models on this key: {found or 'none listed'}")
    return sorted(found, key=lambda n: ("preview" in n, "pro" in n, n)) + [m for m in MODELS if m not in found]


MODELS = discover_models() if not os.getenv("IMAGE_MODEL") else MODELS


def to_frame(img_bytes):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    iw, ih = im.size
    target = W / H
    if iw / ih > target:  # too wide -> crop sides
        nw = int(ih * target)
        im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
    else:                 # too tall -> crop bottom
        nh = int(iw / target)
        im = im.crop((0, 0, iw, nh))
    return im.resize((W, H), Image.LANCZOS)


def generate(prompt, image_path):
    global working_model
    with open(image_path, "rb") as f:
        img = f.read()
    mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"
    parts = [types.Part.from_bytes(data=img, mime_type=mime), types.Part.from_text(text=prompt)]
    models = [working_model] if working_model else MODELS
    last_err = None
    for m in models:
        for attempt in range(3):
            try:
                kw = dict(response_modalities=["IMAGE"])
                try:
                    cfg = types.GenerateContentConfig(**kw, image_config=types.ImageConfig(aspect_ratio="4:5"))
                except Exception:
                    cfg = types.GenerateContentConfig(**kw)
                resp = client.models.generate_content(model=m, contents=[types.Content(role="user", parts=parts)],
                                                      config=cfg)
                for cand in resp.candidates or []:
                    for p in (cand.content.parts if cand.content else []) or []:
                        if getattr(p, "inline_data", None) and p.inline_data.data:
                            if working_model != m:
                                log(f"Using image model: {m}")
                            working_model = m
                            return p.inline_data.data
                last_err = "model returned no image (it may have refused this request)"
                break
            except Exception as e:
                msg = str(e)
                last_err = msg
                log(f"  {m}: {msg[:160]}")
                if "limit: 0" in msg or "not found" in msg.lower() or "404" in msg or "not supported" in msg.lower():
                    break  # this model isn't available on this key - try the next one
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    log(f"  rate limited on {m}, waiting 40s...")
                    time.sleep(40)
                    continue
                break
    raise RuntimeError(last_err)


def make(name, prompt, src):
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        return path
    log(f"Drawing {name} ...")
    data = generate(prompt, src)
    to_frame(data).save(path)
    log(f"  saved {path}")
    time.sleep(2)
    return path


def main():
    ref = next((f for f in ("reference.png", "reference.jpg", "reference.jpeg") if os.path.exists(f)), None)
    if not ref:
        log("ERROR: put a reference image in this folder as reference.png")
        return 1
    try:
        base = make("neutral_idle.png", BASE_PROMPT, ref)
        make("neutral_talk.png", TALK, base)
        make("neutral_blink.png", BLINK, base)
        for mood, desc in MOODS.items():
            idle = make(f"{mood}_idle.png", KEEP + f"Change ONLY her facial expression to: {desc}. "
                                                    "Keep her mouth closed unless the expression needs it.", base)
            make(f"{mood}_talk.png", TALK, idle)
            make(f"{mood}_blink.png", BLINK, idle)
    except Exception as e:
        log(f"STOPPED: {e}")
        if "limit: 0" in str(e) or "free_tier" in str(e):
            log("Your free key has no image-generation quota. See the instructions in chat for the free website route.")
        return 1
    log("ALL DONE - 24 frames in character_new/")
    return 0


if __name__ == "__main__":
    code = main()
    have = len([f for f in os.listdir(OUT) if f.endswith(".png")])
    log(f"{have}/24 frames ready.")
    sys.exit(code)
