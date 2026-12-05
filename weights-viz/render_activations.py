"""Animate a layer x token activation heatmap as the model reads the prompt left to right.

Rows are layers 0-31 (top to bottom), columns are the prompt's tokens. Each cell is how much that
layer's MLP writes for that token, scaled within its layer so every layer's strongest word is bright.
A side panel lists the MLP neurons that have fired hardest so far, and on which word.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import BG, INK, INK2, MUTED, colormap, _font, _rgb

FPS, SECONDS, HOLD = 30, 10.0, 1.5
SIZE = (1200, 900)
WINDOW = 36  # tokens visible at once; longer prompts scroll
GAMMA = 1.3  # >1 keeps ordinary words dark so the standout ones pop


def _label_image(text, font, max_w):
    """A token label rotated to read bottom-to-top, trimmed to fit."""
    if len(text) > 14:
        text = text[:13] + "…"
    w = int(font.getlength(text)) + 4
    im = Image.new("RGBA", (min(w, max_w), font.size + 6), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((0, 0), text, font=font, fill=INK2)
    return im.rotate(60, expand=True, resample=Image.BICUBIC)


def render(result: dict, out_dir: Path, size=SIZE, video_name="activations-10s.mp4", image_name="frame-last.jpg"):
    W, H = size
    lt = np.array(result["layer_token"], dtype=np.float64)  # (L, T)
    L, T = lt.shape
    # Stretch each layer between its quietest and strongest words (layers differ in size by >10x),
    # so colour shows which words a layer reacts to, not which layer is biggest.
    lo = np.percentile(lt, 5, axis=1, keepdims=True)
    hi = np.percentile(lt, 97, axis=1, keepdims=True)
    norm = np.clip((lt - lo) / np.where(hi > lo, hi - lo, 1), 0, 1) ** GAMMA
    colors = colormap(norm)

    f_tick, f_label, f_small, f_head = _font(17), _font(18), _font(16), _font(20)
    labels = [_label_image(t, f_label, 220) for t in result["tokens"]]
    running = result["running"]

    pad = 40
    x0, x1 = 96, 840
    y0, y1 = 112, 660
    px0 = 880  # side panel
    vis = min(T, WINDOW)
    cw = min((x1 - x0) / vis, 64)
    x1 = x0 + cw * vis
    ch = (y1 - y0) / L
    n_frames, n_move = int(FPS * SECONDS), int(FPS * (SECONDS - HOLD))

    def frame(progress):
        """progress in [0, T]: how many tokens have been read (fractional = fading in)."""
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        k = min(int(progress), T - 1) if progress < T else T - 1
        start = int(min(max(0, np.ceil(progress) - vis), T - vis))
        d.text((pad, pad), f"reading token {min(int(np.ceil(progress)), T)} / {T}", font=f_head, fill=INK)
        d.text((x0, y0 - 12), "layers (top to bottom)  ·  words (left to right)", font=f_small, fill=MUTED, anchor="lb")
        for r in range(0, L, 4):
            d.text((x0 - 12, y0 + (r + 0.5) * ch), str(r), font=f_tick, fill=INK2, anchor="rm")
        for c in range(vis):
            t = start + c
            seen = np.clip(progress - t, 0, 1)
            if seen <= 0:
                continue
            for r in range(L):
                rgb = np.array(BG) * (1 - seen) + colors[r, t] * seen
                d.rectangle([x0 + c * cw + 1, y0 + r * ch + 1, x0 + (c + 1) * cw - 1, y0 + (r + 1) * ch - 1],
                            fill=_rgb(rgb))
            lab = labels[t]
            img.paste(lab, (int(x0 + (c + 0.5) * cw - lab.width + 8), int(y1 + 10)), lab)
        if start > 0:
            d.text((x0, y1 + 200), f"+ {start} earlier tokens", font=f_small, fill=MUTED)

        # Colour key
        ky = H - pad - 10
        for i, rgb in enumerate(colormap(np.linspace(0, 1, 200))):
            d.line([(x0 + i, ky - 10), (x0 + i, ky)], fill=_rgb(rgb))
        d.text((x0 - 8, ky - 5), "quiet", font=f_small, fill=MUTED, anchor="rm")
        d.text((x0 + 208, ky - 5), "layer's strongest response", font=f_small, fill=MUTED, anchor="lm")

        # Side panel: strongest neurons so far
        d.text((px0, y0 - 12), "strongest neurons so far (× layer typical)", font=f_small, fill=MUTED, anchor="lb")
        rows = running[k] if progress > 0 else []
        top_v = rows[0]["value"] if rows else 1.0
        for i, n in enumerate(rows):
            yy = y0 + 12 + i * 96
            d.text((px0, yy), f"L{n['layer']} · #{n['neuron']}", font=f_label, fill=INK)
            d.text((px0, yy + 28), f"“{n['token'][:16]}”", font=f_head, fill=_rgb(colormap(np.array([0.92]))[0]))
            bw = 260 * max(n["value"], 0) / top_v
            d.rectangle([px0, yy + 62, px0 + bw, yy + 68], fill=_rgb(colormap(np.array([0.55]))[0]))
            d.text((px0 + 268, yy + 65), f"{n['value']:.0f}×", font=f_small, fill=MUTED, anchor="lm")
        return img

    out_dir.mkdir(parents=True, exist_ok=True)
    last = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_frames):
            u = min(i / (n_move - 1), 1.0)
            last = frame(u * T)
            last.save(f"{tmp}/{i:04d}.png", compress_level=1)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
            "-movflags", "+faststart", str(out_dir / video_name),
        ], check=True)
    last.save(out_dir / image_name, quality=90)
