"""Makes the companion's video clips with Google's Veo (via GEMINI_API_KEY). Saves into clips_raw/."""
import os, sys, time
from dotenv import load_dotenv
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); load_dotenv()
import certifi; os.environ.setdefault("SSL_CERT_FILE", certifi.where())
from google import genai
from google.genai import types
LOG = open("make_clips.log", "a", encoding="utf-8")
def log(m):
    m = time.strftime("[%H:%M:%S] ") + m; print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
c = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
veo = sorted([m.name.replace("models/", "") for m in c.models.list() if "veo" in m.name], reverse=True)
log(f"Video models on this key: {veo}")
os.makedirs("clips_raw", exist_ok=True)
STYLE = " Plain black background, camera completely still, head-and-shoulders framing, same anime art style and character, smooth natural motion, no text."
JOBS = [
    ("idle_1", "neutral_idle.png", "She breathes softly, blinks, glances to the side and back with small natural head movements."),
    ("talk_1", "neutral_idle.png", "She talks casually to the camera, mouth moving naturally as she speaks, small head nods."),
    ("happy_1", "happy_idle.png", "She laughs and smiles brightly."),
    ("shy_1", "shy_idle.png", "She blushes and looks away shyly, touching her cap."),
    ("teasing_1", "teasing_idle.png", "She smirks and raises an eyebrow playfully."),
    ("annoyed_1", "annoyed_idle.png", "She rolls her eyes and pouts."),
    ("sleepy_1", "sleepy_idle.png", "She yawns sleepily and rubs her eye."),
    ("surprised_1", "surprised_idle.png", "She gasps, eyes widening in surprise."),
]
for name, img, prompt in JOBS:
    out = os.path.join("clips_raw", name + ".mp4")
    if os.path.exists(out):
        continue
    with open(os.path.join("character", img), "rb") as f:
        image = types.Image(image_bytes=f.read(), mime_type="image/png")
    done = False
    for model in veo:
        try:
            log(f"{name}: asking {model} ...")
            op = c.models.generate_videos(model=model, prompt=prompt + STYLE, image=image,
                                          config=types.GenerateVideosConfig(number_of_videos=1))
            while not op.done:
                time.sleep(8); op = c.operations.get(op)
            vids = (op.response.generated_videos if op.response else None) or []
            if not vids:
                log(f"  {model}: no video returned ({getattr(op, 'error', None)})"); continue
            c.files.download(file=vids[0].video); vids[0].video.save(out)
            log(f"  saved {out}"); done = True; break
        except Exception as e:
            log(f"  {model}: {str(e)[:200]}")
            if "limit: 0" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "billing" in str(e).lower():
                continue
    if not done:
        log(f"STOPPED at {name}: no video model would make it on this key."); break
log("finished")
