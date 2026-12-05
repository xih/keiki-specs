"""Draw the weight-change heatmap frames with PIL and encode a 10 s mp4 + last-frame jpg."""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SECONDS, HOLD = 1200, 630, 30, 10.0, 1.5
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


def _frame(grid, vmax, step_label, fonts):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    rows, cols = grid.shape
    x0, y0, x1, y1 = 96, 46, 1056, 520
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    colors = colormap((np.clip(grid / vmax, 0, 1)) ** GAMMA)
    for r in range(rows):
        for c in range(cols):
            d.rectangle([x0 + c * cw + 2, y0 + r * ch + 2, x0 + (c + 1) * cw - 2, y0 + (r + 1) * ch - 2],
                        fill=tuple(int(v) for v in colors[r, c]))
        d.text((x0 - 12, y0 + (r + 0.5) * ch), LABELS[r], font=fonts["label"], fill=INK2, anchor="rm")
    for c in range(0, cols, 4):
        d.text((x0 + (c + 0.5) * cw, y1 + 14), str(c), font=fonts["tick"], fill=INK2, anchor="mt")
    d.text(((x0 + x1) / 2, y1 + 44), "layer", font=fonts["tick"], fill=MUTED, anchor="mt")

    bx0, bx1 = 1078, 1092
    bar = colormap(np.linspace(1, 0, int(y1 - y0)))
    for k, rgb in enumerate(bar):
        d.line([(bx0, y0 + k), (bx1, y0 + k)], fill=tuple(int(v) for v in rgb))
    for f in (0, 0.25, 0.5, 0.75, 1.0):
        y = y1 - f * (y1 - y0)
        v = vmax * f ** (1 / GAMMA)
        txt = f"{v:.4f}" if v < 0.01 else f"{v:.3f}"
        d.text((bx1 + 8, y), ("≥ " if f == 1.0 else "") + txt, font=fonts["tick"], fill=MUTED, anchor="lm")
    d.text(((bx0 + bx1) / 2, y0 - 12), "change", font=fonts["tick"], fill=MUTED, anchor="mb")
    d.text((x0, H - 22), step_label, font=fonts["tick"], fill=MUTED, anchor="ls")
    return img


def render(result: dict, out_dir: Path):
    grids = np.array(result["grids"])  # (steps + 1, 7, layers)
    losses = result["losses"]
    # Top of the scale at the 98th percentile so one outlier matrix doesn't flatten the rest.
    vmax = float(np.percentile(grids[-1], 98)) or float(grids[-1].max()) or 1.0
    n_frames, n_move = int(FPS * SECONDS), int(FPS * (SECONDS - HOLD))
    fonts = {"label": _font(22), "tick": _font(17)}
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
            last = _frame(grid, vmax, label, fonts)
            last.save(f"{tmp}/{i:04d}.png", compress_level=1)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
            "-movflags", "+faststart", str(out_dir / "weights-10s.mp4"),
        ], check=True)
    last.save(out_dir / "frame-last.jpg", quality=90)
