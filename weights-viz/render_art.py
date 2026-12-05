"""Text-free 'art' renders of the layer x token activations: matrix, splatter and glow.

Same data and palette as render_activations, but full-bleed with no labels. Every style reveals
the prompt left to right over 8.5 s and holds the finished piece for 1.5 s.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from render import BG, colormap

FPS, SECONDS, HOLD = 30, 10.0, 1.5
SIZE = (1200, 900)
STYLES = ("matrix", "splatter", "glow")
GAMMA = 1.3


def _norm(result):
    lt = np.array(result["layer_token"], dtype=np.float64)  # (L, T)
    lo = np.percentile(lt, 5, axis=1, keepdims=True)
    hi = np.percentile(lt, 97, axis=1, keepdims=True)
    return np.clip((lt - lo) / np.where(hi > lo, hi - lo, 1), 0, 1) ** GAMMA


def _matrix(norm, progress, W, H, gap=2):
    """Full-bleed grid; columns fade in as they're read. Returns float RGB (H, W, 3) in 0..1."""
    L, T = norm.shape
    seen = np.clip(progress - np.arange(T), 0, 1)  # (T,)
    rgb = colormap(norm).astype(np.float64) / 255  # (L, T, 3)
    bg = np.array(BG) / 255
    rgb = bg + (rgb - bg) * seen[None, :, None]
    ys = np.minimum((np.arange(H) * L) // H, L - 1)
    xs = np.minimum((np.arange(W) * T) // W, T - 1)
    img = rgb[ys][:, xs]
    # Dark gaps between cells (skipped when cells are too thin to keep them).
    if W / T >= 6:
        edge_x = np.diff(np.concatenate([[-1], xs])) != 0
        for x in np.flatnonzero(edge_x):
            img[:, max(0, x - gap // 2):x + gap - gap // 2] = bg
    edge_y = np.diff(np.concatenate([[-1], ys])) != 0
    for y in np.flatnonzero(edge_y):
        img[max(0, y - gap // 2):y + gap - gap // 2] = bg
    return img


def _blob_sprites(n=24, size=128, seed=7):
    """Irregular paint-splat alpha masks: a soft core, lumpy rim and a few flung droplets."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1) * 2 - 1
    r = np.hypot(xx, yy)
    ang = np.arctan2(yy, xx)
    out = []
    for _ in range(n):
        # A round ink blob with a gently wobbling edge (low frequencies only, so no star points).
        rim = 0.40 + sum(rng.uniform(0.01, 0.035) * np.sin(k * ang + rng.uniform(0, 6.28)) for k in (2, 3, 5))
        core = np.clip((rim - r) / 0.14, 0, 1) ** 0.7
        drops = np.zeros_like(r)
        for _ in range(rng.integers(5, 12)):
            a, d = rng.uniform(0, 6.28), rng.uniform(0.5, 0.95)
            cx, cy, s = d * np.cos(a), d * np.sin(a), rng.uniform(0.02, 0.09) * (1.1 - d)
            drops = np.maximum(drops, np.clip((s - np.hypot(xx - cx, yy - cy)) / 0.03, 0, 1))
        out.append(np.maximum(core, drops))
    return out


def render(result: dict, out_dir: Path, style="matrix", size=SIZE, video_name="art-10s.mp4", image_name="art-last.jpg"):
    assert style in STYLES, style
    W, H = size
    norm = _norm(result)
    L, T = norm.shape
    n_frames, n_move = int(FPS * SECONDS), int(FPS * (SECONDS - HOLD))
    bg = np.array(BG, dtype=np.float64) / 255

    if style == "splatter":
        rng = np.random.default_rng(11)
        sprites = _blob_sprites()
        cell_w, cell_h = W / T, H / L
        base = max(np.sqrt(cell_w * cell_h) * 2.0, 14)  # from cell area, so long prompts still splat
        floor = 0.18 if T <= 60 else 0.35  # fewer, bigger splats when there are thousands of cells
        splats = []
        for t in range(T):
            for l in range(L):
                v = norm[l, t]
                if v < floor:
                    continue
                d = int(np.clip(base * (0.6 + 1.6 * v), 8, 260))
                sprite = np.asarray(Image.fromarray((sprites[rng.integers(len(sprites))] * 255).astype(np.uint8))
                                    .resize((d, d), Image.BILINEAR), dtype=np.float64) / 255
                cx = (t + 0.5 + rng.uniform(-0.35, 0.35)) * cell_w
                cy = (l + 0.5 + rng.uniform(-0.35, 0.35)) * cell_h
                color = colormap(np.array([v]))[0].astype(np.float64) / 255
                # Each splat lands when its word is read, dripping down the layers.
                splats.append((t + l / L * 0.8, sprite, cx, cy, color, 0.55 + 0.45 * v))
        splats.sort(key=lambda s: s[0])
        settled = np.tile(bg, (H, W, 1))

        def paint(canvas, sp, scale):
            _, sprite, cx, cy, color, alpha = sp
            if scale != 1:
                d = max(2, int(sprite.shape[0] * scale))
                sprite = np.asarray(Image.fromarray((sprite * 255).astype(np.uint8)).resize((d, d), Image.BILINEAR),
                                    dtype=np.float64) / 255
            h, w = sprite.shape
            x0, y0 = int(cx - w / 2), int(cy - h / 2)
            sx0, sy0 = max(0, -x0), max(0, -y0)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x0 + w - sx0), min(H, y0 + h - sy0)
            if x1 <= x0 or y1 <= y0:
                return
            a = sprite[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0), None] * alpha
            region = canvas[y0:y1, x0:x1]
            canvas[y0:y1, x0:x1] = 1 - (1 - region) * (1 - a * color)  # screen blend: paint glows where it overlaps

        settle_i = 0
        land = 6 / FPS * (T / (SECONDS - HOLD))  # splat grow time, in tokens

    out_dir.mkdir(parents=True, exist_ok=True)
    last = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_frames):
            u = min(i / (n_move - 1), 1.0)
            progress = u * (T + 0.8)
            if style == "matrix":
                img = _matrix(norm, progress, W, H)
            elif style == "glow":
                img = _matrix(norm, progress, W, H, gap=3)
                small = Image.fromarray((img * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
                bloom = np.asarray(small.filter(ImageFilter.GaussianBlur(radius=W / 240)).resize((W, H), Image.BILINEAR),
                                   dtype=np.float64) / 255
                img = 1 - (1 - img) * (1 - bloom * 0.9)
                if progress < T:  # scan beam at the word being read
                    x = progress / T * W
                    beam = np.exp(-((np.arange(W) - x) / (W / 90)) ** 2)[None, :, None]
                    img = 1 - (1 - img) * (1 - beam * np.array([1.0, 0.94, 0.79]) * 0.55)
            else:
                while settle_i < len(splats) and splats[settle_i][0] + land <= progress:
                    paint(settled, splats[settle_i], 1.0)
                    settle_i += 1
                img = settled.copy()
                j = settle_i
                while j < len(splats) and splats[j][0] <= progress:
                    k = (progress - splats[j][0]) / land  # 0..1 through the landing
                    paint(img, splats[j], min(1.15, 0.2 + 1.1 * k) if k < 0.85 else 1.0)
                    j += 1
            last = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
            last.save(f"{tmp}/{i:04d}.png", compress_level=1)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
            "-movflags", "+faststart", str(out_dir / video_name),
        ], check=True)
    last.save(out_dir / image_name, quality=90)
