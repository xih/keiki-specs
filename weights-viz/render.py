"""Draw the weight-change heatmap frames with PIL and encode a 10 s mp4 + last-frame jpg.

Any frame size works. Landscape frames put layers across and modules down; portrait frames
flip that (modules across, layers down) so cells stay readable.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS, SECONDS, HOLD = 30, 10.0, 1.5
DEFAULT_SIZE = (1200, 630)
BG = (2, 0, 23)
INK, INK2, MUTED = (240, 236, 248), (196, 188, 214), (140, 130, 165)
# Sampled from the purple/orange gradient reference, dark -> light.
STOPS = ["#050225", "#1b0b68", "#32197e", "#632b88", "#8e398a", "#a25178", "#ca8259", "#e6c37a", "#fff1c9"]
GAMMA = 0.6  # <1 lifts mid-sized changes; the colourbar ticks follow it
LABELS = ["q", "k", "v", "o", "gate", "up", "down"]
FONT = os.environ.get("VIZ_FONT", str(Path(__file__).parent / "fonts" / "ABCDiatypeVariable-Regular.ttf"))

_stops = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in STOPS], dtype=np.float64)


def colormap(x):
    """x in [0, 1] -> uint8 RGB, piecewise linear through STOPS."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0, 1) * (len(STOPS) - 1)
    i = np.minimum(x.astype(int), len(STOPS) - 2)
    t = (x - i)[..., None]
    return ((1 - t) * _stops[i] + t * _stops[i + 1]).astype(np.uint8)


def _font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def _rgb(a):
    return tuple(int(v) for v in a)


def _frame(grid, vmax, step_label, size, fonts):
    W, H = size
    s = min(W, H) / 630  # scale for type and margins
    portrait = H > W
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    pad = round(36 * s)
    label_w = round(78 * s)  # room for "gate"/"down" or layer numbers
    bar_w, bar_gap, bar_text = round(14 * s), round(20 * s), round(76 * s)
    top = pad + round(24 * s)  # room for the "change" title
    bottom = pad + round(70 * s)  # axis numbers, axis title, step label
    x0, x1 = pad + label_w, W - pad - bar_text - bar_w - bar_gap
    y0, y1 = top, H - bottom
    gap = max(1, round(2 * s))

    data = grid.T if portrait else grid  # portrait: rows = layers, cols = modules
    rows, cols = data.shape
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    colors = colormap(np.clip(data / vmax, 0, 1) ** GAMMA)
    for r in range(rows):
        for c in range(cols):
            d.rectangle([x0 + c * cw + gap, y0 + r * ch + gap, x0 + (c + 1) * cw - gap, y0 + (r + 1) * ch - gap],
                        fill=_rgb(colors[r, c]))
    if portrait:
        for c in range(cols):
            d.text((x0 + (c + 0.5) * cw, y1 + round(12 * s)), LABELS[c], font=fonts["label"], fill=INK2, anchor="mt")
        for r in range(0, rows, 4):
            d.text((x0 - round(12 * s), y0 + (r + 0.5) * ch), str(r), font=fonts["tick"], fill=INK2, anchor="rm")
        d.text((pad, y0 - round(12 * s)), "layer", font=fonts["tick"], fill=MUTED, anchor="lb")
    else:
        for r in range(rows):
            d.text((x0 - round(12 * s), y0 + (r + 0.5) * ch), LABELS[r], font=fonts["label"], fill=INK2, anchor="rm")
        for c in range(0, cols, 4):
            d.text((x0 + (c + 0.5) * cw, y1 + round(12 * s)), str(c), font=fonts["tick"], fill=INK2, anchor="mt")
        d.text(((x0 + x1) / 2, y1 + round(40 * s)), "layer", font=fonts["tick"], fill=MUTED, anchor="mt")

    bx0 = x1 + bar_gap
    bx1 = bx0 + bar_w
    for k, rgb in enumerate(colormap(np.linspace(1, 0, int(y1 - y0)))):
        d.line([(bx0, y0 + k), (bx1, y0 + k)], fill=_rgb(rgb))
    for f in (0, 0.25, 0.5, 0.75, 1.0):
        y = y1 - f * (y1 - y0)
        v = vmax * f ** (1 / GAMMA)
        txt = f"{v:.4f}" if v < 0.01 else f"{v:.3f}"
        d.text((bx1 + round(8 * s), y), ("≥ " if f == 1.0 else "") + txt, font=fonts["tick"], fill=MUTED, anchor="lm")
    d.text(((bx0 + bx1) / 2, y0 - round(12 * s)), "change", font=fonts["tick"], fill=MUTED, anchor="mb")
    d.text((pad, H - pad + round(6 * s)), step_label, font=fonts["tick"], fill=MUTED, anchor="ls")
    return img


def render(result: dict, out_dir: Path, size=DEFAULT_SIZE, video_name="weights-10s.mp4", image_name="frame-last.jpg"):
    grids = np.array(result["grids"])  # (steps + 1, 7, layers)
    losses = result["losses"]
    # Top of the scale at the 98th percentile so one outlier matrix doesn't flatten the rest.
    vmax = float(np.percentile(grids[-1], 98)) or float(grids[-1].max()) or 1.0
    n_frames, n_move = int(FPS * SECONDS), int(FPS * (SECONDS - HOLD))
    s = min(size) / 630
    fonts = {"label": _font(round(22 * s)), "tick": _font(round(17 * s))}
    out_dir.mkdir(parents=True, exist_ok=True)
    last = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_frames):
            u = min(i / (n_move - 1), 1.0)
            u = u * u * (3 - 2 * u)  # ease in-out
            pos = u * (len(grids) - 1)
            j = min(int(pos), len(grids) - 2)
            w = pos - j
            grid = (1 - w) * grids[j] + w * grids[j + 1]
            step = round(pos)
            label = f"step {step} / {len(grids) - 1}   ·   loss {losses[step]:.2f}"
            last = _frame(grid, vmax, label, size, fonts)
            last.save(f"{tmp}/{i:04d}.png", compress_level=1)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
            "-movflags", "+faststart", str(out_dir / video_name),
        ], check=True)
    last.save(out_dir / image_name, quality=90)
