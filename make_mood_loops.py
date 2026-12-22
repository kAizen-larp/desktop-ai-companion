"""Makes short reaction video loops for moods that don't have AI clips yet, from the character art.
Each loop moves the head, switches between the idle / blink / talk frames with soft crossfades,
and starts and ends in the resting pose so it blends with the other clips.
Run:  python make_mood_loops.py          (writes character/clips/<mood>_free.mp4)
"""
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHAR = os.path.join(HERE, "character")
OUT = os.path.join(CHAR, "clips")
FPS = 24
W, H = 512, 640


def load(mood, frame):
    p = os.path.join(CHAR, f"{mood}_{frame}.png")
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def ease(t):                      # smooth 0..1
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def bump(t, a, b):                # 0 -> 1 -> 0 between a and b
    if t <= a or t >= b:
        return 0.0
    x = (t - a) / (b - a)
    return math.sin(math.pi * x)


def spring(t, start, amp, freq=3.0, damp=4.0):
    """A quick move that overshoots and settles (like a startle or a jerk awake)."""
    if t < start:
        return 0.0
    x = t - start
    return amp * (1 - math.exp(-damp * x) * math.cos(2 * math.pi * freq * x))


def pose(img, rot=0.0, dx=0.0, dy=0.0, scale=1.0, sx=1.0):
    """Rotate about the neck, shift, scale; sx < 1 squashes sideways (a small turn of the head)."""
    cx, cy = W / 2, H * 0.78
    m = cv2.getRotationMatrix2D((cx, cy), rot, scale)
    m[0, :] *= sx
    m[0, 2] += cx * (1 - sx) + dx
    m[1, 2] += dy
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


class Track:
    """Which still is showing when, with crossfades between them."""

    def __init__(self, base, keys, fade=0.12):
        self.base, self.keys, self.fade = base, sorted(keys), fade   # keys: (start, end, name)

    def weight(self, t, a, b):
        f = self.fade
        if t < a - f or t > b + f:
            return 0.0
        if t < a:
            return ease((t - (a - f)) / f)
        if t > b:
            return 1 - ease((t - b) / f)
        return 1.0

    def frame(self, t, imgs):
        out = imgs[self.base].astype(np.float32)
        for a, b, name in self.keys:
            w = self.weight(t, a, b)
            if w > 0:
                out = cv2.addWeighted(out, 1 - w, imgs[name].astype(np.float32), w, 0)
        return out.astype(np.uint8)


def breathe(t, rate=0.25, amt=0.006):
    return 1 + amt * math.sin(2 * math.pi * rate * t)


# ---------------------------------------------------------------- the moods
def sleepy(t):
    # head droops while the eyes close ... jerks awake ... yawns ... slow heavy blink
    droop = ease(t / 1.6) * (1 - ease((t - 1.9) / 0.15)) if t < 2.1 else 0.0
    jerk = spring(t, 1.95, 1.0, freq=2.2, damp=5.0) - 1.0 if t >= 1.95 else 0.0   # -1 -> 0 with overshoot
    yawn = bump(t, 2.7, 4.0)
    rot = 5.5 * droop + 2.0 * (-jerk) * 0.4 + 1.5 * yawn
    dy = 16 * droop - 6 * jerk * 0.3 - 4 * yawn
    scale = breathe(t, 0.2) + 0.012 * yawn
    return dict(rot=rot, dy=dy, scale=scale)


SLEEPY_KEYS = [(0.6, 1.95, "blink"), (2.8, 3.9, "talk"), (4.35, 4.6, "blink")]


def sad(t):
    sway = math.sin(2 * math.pi * t / 5.0)
    low = ease(t / 1.2) * (1 - ease((t - 4.0) / 1.0))
    return dict(rot=-2.5 * low + 1.2 * sway * low, dx=4 * sway * low, dy=10 * low, scale=breathe(t, 0.18, 0.008))


SAD_KEYS = [(1.6, 2.15, "blink"), (3.2, 3.9, "talk")]


def annoyed(t):
    turn = ease((t - 0.15) / 0.22) * (1 - ease((t - 2.6) / 0.5))       # sharp "hmph" turn away
    shake = math.exp(-3.5 * max(0, t - 0.4)) * math.sin(2 * math.pi * 3.2 * max(0, t - 0.4)) if t > 0.4 else 0
    return dict(rot=6.0 * turn + 2.2 * shake, dx=-10 * turn, sx=1 - 0.05 * turn, dy=-3 * turn,
                scale=breathe(t, 0.3))


ANNOYED_KEYS = [(0.35, 0.75, "talk"), (1.7, 1.85, "blink"), (2.9, 3.3, "talk")]


def surprised(t):
    jump = spring(t, 0.12, 1.0, freq=2.6, damp=4.5) * (1 - ease((t - 2.4) / 0.9))
    return dict(dy=-14 * jump, scale=1 + 0.05 * jump, rot=-1.5 * jump, sx=1 + 0.01 * jump)


SURPRISED_KEYS = [(0.15, 1.1, "talk"), (1.7, 1.82, "blink"), (2.0, 2.12, "blink")]


# ---------------------------------------------------------------- face touches (stronger expressions)
_YY, _XX = np.mgrid[0:H, 0:W].astype(np.float32)


def _g(cx, cy, sig):
    return np.exp(-((_XX - cx) ** 2 + (_YY - cy) ** 2) / (2 * sig * sig)).astype(np.float32)


def warp(img, moves):
    """moves: (x, y, dx, dy, sigma) - pushes the art near (x, y) by (dx, dy), smoothly."""
    mx, my = _XX.copy(), _YY.copy()
    for x, y, dx, dy, sig in moves:
        g = _g(x, y, sig)
        mx -= dx * g
        my -= dy * g
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def widen(img, cx, cy, k, sig):
    g = _g(cx, cy, sig)
    mx = _XX - (_XX - cx) * k * g
    my = _YY - (_YY - cy) * k * g
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def overlay(img, layer, alpha):
    """layer: BGR drawing, alpha: 0..1 float mask"""
    a = alpha[..., None]
    return (img.astype(np.float32) * (1 - a) + layer.astype(np.float32) * a).astype(np.uint8)


def star(layer, mask, x, y, r, a=1.0):
    pts = []
    for i in range(8):
        ang = i * math.pi / 4
        rr = r if i % 2 == 0 else r * 0.28
        pts.append((x + rr * math.cos(ang), y + rr * math.sin(ang)))
    pts = np.array([[int(px * 4), int(py * 4)] for px, py in pts], np.int32)
    cv2.fillPoly(layer, [pts], (255, 255, 255), cv2.LINE_AA, shift=2)
    cv2.fillPoly(mask, [pts], a, cv2.LINE_AA, shift=2)


L_EYE, R_EYE = (160, 300), (292, 282)


def sad_face(img, t, name):
    # inner brow ends lift, outer ends drop, mouth corners pull down, lip trembles
    trem = 1.6 * math.sin(2 * math.pi * 7 * t) * bump(t, 2.2, 4.2)
    img = warp(img, [(190, 278, 3, -10, 13), (234, 246, -3, -10, 13),
                     (122, 258, 0, 4, 14), (330, 234, 0, 4, 14),
                     (203, 425, 0, 6, 10), (281, 420, 0, 6, 10),
                     (242, 432, 0, trem, 16)])
    layer = np.zeros_like(img)
    mask = np.zeros((H, W), np.float32)
    if name != "blink":                                   # watery shine along the lower lids
        for (cx, cy) in (L_EYE, R_EYE):
            cv2.ellipse(layer, (cx * 4, (cy + 9) * 4), (17 * 4, 4 * 4), 0, 10, 170, (255, 245, 235), 2, cv2.LINE_AA, 2)
            cv2.ellipse(mask, (cx * 4, (cy + 9) * 4), (17 * 4, 4 * 4), 0, 10, 170, 0.55, 2, cv2.LINE_AA, 2)
    # one tear wells up and rolls down her cheek
    if t > 1.0:
        k = ease((t - 1.3) / 2.2)
        ty = 318 + 70 * k
        tx = 168 + 6 * k
        size = 3.2 + 1.5 * ease((t - 1.0) / 0.4)
        fade = 1 - ease((t - 3.9) / 0.6)
        cv2.circle(layer, (int(tx * 4), int(ty * 4)), int(size * 4), (250, 235, 215), -1, cv2.LINE_AA, 2)
        cv2.circle(mask, (int(tx * 4), int(ty * 4)), int(size * 4), 0.75 * fade, -1, cv2.LINE_AA, 2)
        if k > 0.02:                                     # wet trail
            cv2.line(layer, (168 * 4, 320 * 4), (int(tx * 4), int(ty * 4)), (240, 225, 210), 4, cv2.LINE_AA, 2)
            cv2.line(mask, (168 * 4, 320 * 4), (int(tx * 4), int(ty * 4)), 0.3 * fade, 4, cv2.LINE_AA, 2)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    img = overlay(img, layer, mask)
    # cooler, dimmer light
    lut_b = np.clip(np.arange(256) * 1.02 + 4, 0, 255).astype(np.uint8)
    lut_g = np.clip(np.arange(256) * 0.93, 0, 255).astype(np.uint8)
    lut_r = np.clip(np.arange(256) * 0.86, 0, 255).astype(np.uint8)
    b, g, r = cv2.split(img)
    return cv2.merge([cv2.LUT(b, lut_b), cv2.LUT(g, lut_g), cv2.LUT(r, lut_r)])


def sad2(t):
    low = ease(t / 1.0) * (1 - ease((t - 4.6) / 0.8))
    sniff = spring(t, 2.15, 1.0, freq=3.0, damp=6.0) - 1.0 if 2.15 <= t < 3.2 else 0.0
    return dict(rot=-3.0 * low, dx=-3 * low, dy=12 * low - 4 * sniff * low, scale=breathe(t, 0.18, 0.009))


SAD2_KEYS = [(0.9, 1.25, "blink"), (3.3, 3.7, "blink")]

_PARTS = [(-1, 0.10, 0.55), (1, 0.45, 0.35), (-1, 1.30, 0.75), (1, 1.70, 0.20),
          (-1, 2.40, 0.40), (1, 2.85, 0.70), (-1, 3.40, 0.25), (1, 3.90, 0.60)]


def excited_face(img, t, name):
    up = 0.6 + 0.4 * bump(t, 0.1, 1.2) + 0.4 * bump(t, 1.5, 2.6)
    le, re_ = (167, 277), (312, 255)                     # her eyes sit higher in the excited art
    img = warp(img, [(150, 222, 0, -8 * up, 22), (300, 198, 0, -8 * up, 22)])
    if name != "blink":
        img = widen(img, *le, 0.10, 24)
        img = widen(img, *re_, 0.10, 24)
    layer = np.zeros_like(img)
    mask = np.zeros((H, W), np.float32)
    # rosy cheeks
    for cx, cy in ((148, 325), (335, 302)):
        cv2.ellipse(layer, (cx, cy), (30, 15), -8, 0, 360, (150, 120, 255), -1, cv2.LINE_AA)
        cv2.ellipse(mask, (cx, cy), (30, 15), -8, 0, 360, 0.28, -1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), 7)
    layer = cv2.GaussianBlur(layer, (0, 0), 7)
    img = overlay(img, layer, mask)
    layer = np.zeros_like(img)
    mask = np.zeros((H, W), np.float32)
    if name != "blink":                                   # sparkles in her eyes
        tw = 0.75 + 0.25 * math.sin(2 * math.pi * 2.5 * t)
        star(layer, mask, le[0] + 6, le[1] - 6, 6 * tw)
        star(layer, mask, re_[0] + 6, re_[1] - 6, 6 * tw)
    for side, t0, h in _PARTS:                           # little sparkles popping around her head
        life = (t - t0) / 0.9
        if 0 <= life <= 1:
            x = W / 2 + side * (150 + 40 * h)
            y = 200 + 260 * h - 50 * life
            star(layer, mask, x, y, 11 * bump(life, 0, 1), 0.9)
    img = overlay(img, layer, cv2.GaussianBlur(mask, (0, 0), 0.7))
    return img


def excited2(t):
    hop = abs(math.sin(math.pi * t / 0.38)) * (bump(t, 0.05, 1.25) + bump(t, 1.55, 2.75))
    wig = math.sin(2 * math.pi * 1.3 * t) * (1 - ease((t - 3.4) / 0.6))
    return dict(dy=-13 * hop, rot=2.8 * wig, scale=1 + 0.025 * hop + 0.004, sx=1 - 0.012 * hop)


EXCITED2_KEYS = [(0.15, 1.0, "talk"), (1.6, 2.5, "talk"), (3.05, 3.18, "blink")]



# ---------------------------------------------------------------- teasing: a friendly grin and a wink
def make_wink(img):
    """Closes her left eye into a happy ^ wink (fills the eye with skin, draws the closed lid)."""
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (157, 280), (49, 30), 8, 0, 360, 255, -1)
    out = cv2.inpaint(img, m, 15, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(out, (0, 0), 6)                     # smooth the filled skin
    a = cv2.GaussianBlur(cv2.erode(m, np.ones((9, 9))).astype(np.float32) / 255, (0, 0), 5)[..., None]
    out = (out * (1 - a) + soft * a).astype(np.uint8)
    for th, col in ((6, (40, 45, 60)), (4, (18, 18, 26))):    # closed lid: a soft ^ curve
        cv2.ellipse(out, (161 * 4, 292 * 4), (33 * 4, 14 * 4), 4, 195, 345, col, th, cv2.LINE_AA, 2)
    for x1, y1 in ((117, 287), (120, 280)):                    # two little lashes at the outer corner
        cv2.line(out, (129 * 4, 288 * 4), (x1 * 4, y1 * 4), (18, 18, 26), 2, cv2.LINE_AA, 2)
    return out


def teasing_face(img, t, name):
    brow = ease(t / 0.5) * (1 - ease((t - 3.8) / 0.5))
    img = warp(img, [(300, 192, 0, -7 * brow, 20),             # one eyebrow goes up
                     (152, 312, 0, -4 * bump(t, 0.9, 1.9), 18)])   # cheek pushes up with the wink
    layer = np.zeros_like(img)
    mask = np.zeros((H, W), np.float32)
    for cx, cy in ((150, 322), (330, 300)):
        cv2.ellipse(layer, (cx, cy), (28, 14), -8, 0, 360, (150, 120, 255), -1, cv2.LINE_AA)
        cv2.ellipse(mask, (cx, cy), (28, 14), -8, 0, 360, 0.22 + 0.12 * bump(t, 0.9, 2.0), -1, cv2.LINE_AA)
    img = overlay(img, cv2.GaussianBlur(layer, (0, 0), 7), cv2.GaussianBlur(mask, (0, 0), 7))
    life = (t - 1.05) / 0.8                                      # a twinkle next to the wink
    if 0 <= life <= 1:
        layer = np.zeros_like(img)
        mask = np.zeros((H, W), np.float32)
        star(layer, mask, 96 - 10 * life, 258 - 14 * life, 12 * bump(life, 0, 1))
        img = overlay(img, layer, cv2.GaussianBlur(mask, (0, 0), 0.7))
    return img


def teasing2(t):
    tilt = ease(t / 0.5) * (1 - ease((t - 3.8) / 0.6))
    wink = bump(t, 0.95, 1.85)
    giggle = abs(math.sin(math.pi * (t - 2.1) / 0.22)) * bump(t, 2.1, 3.2) if t > 2.1 else 0
    return dict(rot=4.0 * tilt + 2.0 * wink, dx=-5 * tilt, dy=-3 * tilt - 5 * giggle,
                scale=breathe(t, 0.25) + 0.012 * wink)


TEASING2_KEYS = [(1.0, 1.75, "blink"), (2.1, 3.2, "talk")]


MOODS = {
    "sleepy": (sleepy, SLEEPY_KEYS, 5.0),
    "annoyed": (annoyed, ANNOYED_KEYS, 3.8),
    "surprised": (surprised, SURPRISED_KEYS, 3.5),
    "sad": (sad2, SAD2_KEYS, 5.4, sad_face),
    "excited": (excited2, EXCITED2_KEYS, 4.0, excited_face),
    "teasing": (teasing2, TEASING2_KEYS, 4.4, teasing_face),
}


def render(mood, out_dir=OUT):
    fn, keys, dur, *face = MOODS[mood]
    face = face[0] if face else None
    if mood == "teasing":                                  # friendly version: her happy art + a wink
        imgs = {"idle": load("happy", "idle"), "talk": load("happy", "talk")}
        imgs["blink"] = make_wink(imgs["idle"])
    else:
        imgs = {k: load(mood, k) for k in ("idle", "blink", "talk")}
    track = Track("idle", keys)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{mood}_free.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n = int(dur * FPS)
    for i in range(n):
        t = i / FPS
        img = track.frame(t, imgs)
        if face:
            name = max(keys, key=lambda k: track.weight(t, k[0], k[1]))
            name = name[2] if track.weight(t, name[0], name[1]) > 0.5 else "idle"
            img = face(img, t, name)
        frame = pose(img, **fn(t))
        vw.write(frame)
    vw.release()
    return path


if __name__ == "__main__":
    for m in (sys.argv[1:] or MOODS):
        print("made", render(m))
