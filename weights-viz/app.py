"""Weights-viz service: POST a prompt, get back a card URL whose og:video shows the weights moving."""

import html
import json
import os
import secrets
import shutil
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from typing import Literal

from pydantic import BaseModel, Field

DATA = Path(os.environ.get("VIZ_DATA", "/data/runs"))
BASE = os.environ.get("PUBLIC_BASE", "http://localhost:8080").rstrip("/")
TOKEN = os.environ.get("VIZ_TOKEN", "")
KEEP = 300
FILES = {
    "card.html": "text/html; charset=utf-8", "report.html": "text/html; charset=utf-8",
    "weights-10s.mp4": "video/mp4", "activations-10s.mp4": "video/mp4",
    "art.html": "text/html; charset=utf-8", "art-10s.mp4": "video/mp4", "art-last.jpg": "image/jpeg", "frame-last.jpg": "image/jpeg", "result.json": "application/json",
}

app = FastAPI(title="Weights viz")


class VisualizeRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


class ActivationsRequest(VisualizeRequest):
    style: Literal["matrix", "splatter", "glow"] = "matrix"


def _card(run_id, r, top):
    base = f"{BASE}/r/{run_id}"
    short = r["prompt"] if len(r["prompt"]) <= 70 else r["prompt"][:67] + "…"
    title = f"“{short}” · weight change"
    desc = (f"{len(r['modules'])}×{len(r['grids'][0][0])} matrices in SmolLM2-360M after {r['steps']} training steps. "
            f"Biggest: {top[0][1]} layer {top[0][2]}. Tap to watch.")
    e = html.escape
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{e(title)}</title>
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:type" content="video.other">
<meta property="og:url" content="{base}/card.html">
<meta property="og:image" content="{base}/frame-last.jpg">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="og:video" content="{base}/weights-10s.mp4">
<meta property="og:video:secure_url" content="{base}/weights-10s.mp4">
<meta property="og:video:type" content="video/mp4">
<meta property="og:video:width" content="1200"><meta property="og:video:height" content="630">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{base}/frame-last.jpg">
<meta http-equiv="refresh" content="0; url={base}/report.html">
</head><body style="background:#020017;color:#f0ecf8;font-family:system-ui,sans-serif">
<p><a style="color:#e6c37a" href="{base}/report.html">Open the report</a></p></body></html>
"""


def _report(run_id, r, top):
    base = f"{BASE}/r/{run_id}"
    e = html.escape
    rows = "".join(f"<tr><td>{i + 1}</td><td>{m}</td><td>{l}</td><td class=n>{v:.4f}</td></tr>"
                   for i, (v, m, l) in enumerate(top))
    losses = " → ".join(f"{x:.2f}" for x in (r["losses"][0], r["losses"][len(r["losses"]) // 2], r["losses"][-1]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weight Change Run</title>
<style>
:root{{--bg:#fbfaff;--ink:#0c0a14;--ink2:#4c4760;--rule:#e6e2ef;--link:#632b88}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#020017;--ink:#f0ecf8;--ink2:#c4bcd6;--rule:#2a2340;--link:#e6c37a}}}}
:root[data-theme="dark"]{{--bg:#020017;--ink:#f0ecf8;--ink2:#c4bcd6;--rule:#2a2340;--link:#e6c37a}}
*{{box-sizing:border-box}} *:focus,*:focus-visible,*:focus-within{{outline:none}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "ABC Diatype","Helvetica Neue",Arial,sans-serif}}
main{{max-width:960px;margin:0 auto;padding:32px 16px 64px}} h1{{font-size:26px;font-weight:500;margin:0 0 8px}}
h2{{font-size:17px;font-weight:500;margin:28px 0 8px}} p{{color:var(--ink2);margin:0 0 12px}} a{{color:var(--link)}}
blockquote{{margin:0 0 12px;padding:8px 14px;border-left:3px solid var(--link);color:var(--ink)}}
video{{width:100%;height:auto;border-radius:8px;display:block;margin:16px 0;background:#020017}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule)}}
th{{color:var(--ink2);font-weight:500}} .n{{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><main>
<h1>How your prompt moves SmolLM2-360M's weights</h1>
<blockquote>{e(r["prompt"])}</blockquote>
<p>The model's answer: <em>{e(r["reply"][:600])}</em></p>
<video src="{base}/weights-10s.mp4" poster="{base}/frame-last.jpg" controls autoplay muted loop playsinline></video>
<p>Each cell is ‖W<sub>k</sub> − W<sub>0</sub>‖ for one weight matrix after k plain SGD steps (lr {r["lr"]}) on this conversation ({r["tokens"]} tokens). Loss {losses}. The colour scale is shared across the whole video.</p>
<h2>Largest changes after step {r["steps"]}</h2>
<table><thead><tr><th>#</th><th>module</th><th>layer</th><th class=n>change</th></tr></thead><tbody>{rows}</tbody></table>
<p style="margin-top:20px">Model: <a href="https://huggingface.co/{r["model"]}">{r["model"]}</a> · <a href="{base}/result.json">raw numbers</a></p>
</main></body></html>
"""


def _prune():
    runs = sorted(DATA.glob("*"), key=lambda p: p.stat().st_mtime)
    for old in runs[:-KEEP]:
        shutil.rmtree(old, ignore_errors=True)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/v1/visualize")
def visualize(req: VisualizeRequest, authorization: str = Header(default="")):
    if not TOKEN or not secrets.compare_digest(authorization, f"Bearer {TOKEN}"):
        raise HTTPException(401, "bad token")
    import pipeline
    import render

    t0 = time.time()
    r = pipeline.run(req.prompt)
    run_id = secrets.token_urlsafe(9)
    out = DATA / run_id
    render.render(r, out)
    g = np.array(r["grids"][-1])
    labels = [m.replace("_proj", "") for m in r["modules"]]
    top = sorted(((g[i, l], labels[i], l) for i in range(g.shape[0]) for l in range(g.shape[1])), reverse=True)[:10]
    (out / "result.json").write_text(json.dumps(r))
    (out / "card.html").write_text(_card(run_id, r, top))
    (out / "report.html").write_text(_report(run_id, r, top))
    _prune()
    base = f"{BASE}/r/{run_id}"
    return {
        "card_url": f"{base}/card.html", "video_url": f"{base}/weights-10s.mp4",
        "image_url": f"{base}/frame-last.jpg", "report_url": f"{base}/report.html",
        "reply": r["reply"], "loss_start": r["losses"][0], "loss_end": r["losses"][-1],
        "top_changes": [{"module": m, "layer": l, "change": round(float(v), 5)} for v, m, l in top[:3]],
        "seconds": round(time.time() - t0, 1),
    }


def _act_card(run_id, r):
    base = f"{BASE}/r/{run_id}"
    short = r["prompt"] if len(r["prompt"]) <= 70 else r["prompt"][:67] + "…"
    n = r["neurons"][0]
    title = f"“{short}” · activations"
    desc = (f"SmolLM2-360M reading your {len(r['tokens'])} tokens, layer by layer. Strongest neuron: "
            f"L{n['layer']} #{n['neuron']} on “{n['token']}”. Tap to watch.")
    e = html.escape
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{e(title)}</title>
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:type" content="video.other">
<meta property="og:url" content="{base}/card.html">
<meta property="og:image" content="{base}/frame-last.jpg">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="900">
<meta property="og:video" content="{base}/activations-10s.mp4">
<meta property="og:video:secure_url" content="{base}/activations-10s.mp4">
<meta property="og:video:type" content="video/mp4">
<meta property="og:video:width" content="1200"><meta property="og:video:height" content="900">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{base}/frame-last.jpg">
<meta http-equiv="refresh" content="0; url={base}/report.html">
</head><body style="background:#020017;color:#f0ecf8;font-family:system-ui,sans-serif">
<p><a style="color:#e6c37a" href="{base}/report.html">Open the report</a></p></body></html>
"""


def _art_card(run_id, r, style):
    """Card for the text-free render; tapping it plays the video itself."""
    base = f"{BASE}/r/{run_id}"
    short = r["prompt"] if len(r["prompt"]) <= 60 else r["prompt"][:57] + "…"
    title = f"“{short}” · {style}"
    desc = f"{len(r['tokens'])} words × 32 layers of SmolLM2-360M, rendered as {style}."
    e = html.escape
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{e(title)}</title>
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:type" content="video.other">
<meta property="og:url" content="{base}/art.html">
<meta property="og:image" content="{base}/art-last.jpg">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="900">
<meta property="og:video" content="{base}/art-10s.mp4">
<meta property="og:video:secure_url" content="{base}/art-10s.mp4">
<meta property="og:video:type" content="video/mp4">
<meta property="og:video:width" content="1200"><meta property="og:video:height" content="900">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{base}/art-last.jpg">
<meta http-equiv="refresh" content="0; url={base}/art-10s.mp4">
</head><body style="background:#020017"></body></html>
"""


def _act_report(run_id, r):
    base = f"{BASE}/r/{run_id}"
    e = html.escape
    rows = "".join(
        f"<tr><td>{i + 1}</td><td>L{n['layer']} · #{n['neuron']}</td><td>“{e(n['token'])}”</td>"
        f"<td>{e(' · '.join(n['top_tokens']))}</td><td class=n>{n['peak']:.0f}×</td></tr>"
        for i, n in enumerate(r["neurons"]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Activations Run</title>
<style>
:root{{--bg:#fbfaff;--ink:#0c0a14;--ink2:#4c4760;--rule:#e6e2ef;--link:#632b88}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#020017;--ink:#f0ecf8;--ink2:#c4bcd6;--rule:#2a2340;--link:#e6c37a}}}}
:root[data-theme="dark"]{{--bg:#020017;--ink:#f0ecf8;--ink2:#c4bcd6;--rule:#2a2340;--link:#e6c37a}}
*{{box-sizing:border-box}} *:focus,*:focus-visible,*:focus-within{{outline:none}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "ABC Diatype","Helvetica Neue",Arial,sans-serif}}
main{{max-width:960px;margin:0 auto;padding:32px 16px 64px}} h1{{font-size:26px;font-weight:500;margin:0 0 8px}}
h2{{font-size:17px;font-weight:500;margin:28px 0 8px}} p{{color:var(--ink2);margin:0 0 12px}} a{{color:var(--link)}}
blockquote{{margin:0 0 12px;padding:8px 14px;border-left:3px solid var(--link);color:var(--ink)}}
video{{width:100%;height:auto;border-radius:8px;display:block;margin:16px 0;background:#020017}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule)}}
th{{color:var(--ink2);font-weight:500}} .n{{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><main>
<h1>What SmolLM2-360M's neurons do while reading your prompt</h1>
<blockquote>{e(r["prompt"])}</blockquote>
<video src="{base}/activations-10s.mp4" poster="{base}/frame-last.jpg" controls autoplay muted loop playsinline></video>
<p>Inference only: one forward pass, no weights change. Each cell is how much one layer's MLP writes into one token
(‖MLP output‖), stretched within each layer from its quietest to its strongest word, so bright means "this layer reacts to
this word". Layers run top (0) to bottom (31); words left to right; long prompts scroll.</p>
<h2>Neurons that fired hardest</h2>
<p>Each layer's MLP has {r["n_neurons"]:,} neurons. Strength is in multiples of that layer's typical activation, so layers
compare fairly. Whitespace tokens are skipped because a few outlier neurons always spike on them.</p>
<table><thead><tr><th>#</th><th>neuron</th><th>peak word</th><th>top 3 words</th><th class=n>strength</th></tr></thead>
<tbody>{rows}</tbody></table>
<p style="margin-top:20px">Model: <a href="https://huggingface.co/{r["model"]}">{r["model"]}</a> · <a href="{base}/result.json">raw numbers</a></p>
</main></body></html>
"""


@app.post("/v1/activations")
def activations(req: ActivationsRequest, authorization: str = Header(default="")):
    if not TOKEN or not secrets.compare_digest(authorization, f"Bearer {TOKEN}"):
        raise HTTPException(401, "bad token")
    import pipeline
    import render_activations
    import render_art

    t0 = time.time()
    r = pipeline.run_activations(req.prompt)
    run_id = secrets.token_urlsafe(9)
    out = DATA / run_id
    render_activations.render(r, out)
    render_art.render(r, out, style=req.style)
    (out / "result.json").write_text(json.dumps(r))
    (out / "art.html").write_text(_art_card(run_id, r, req.style))
    (out / "card.html").write_text(_act_card(run_id, r))
    (out / "report.html").write_text(_act_report(run_id, r))
    _prune()
    base = f"{BASE}/r/{run_id}"
    return {
        "card_url": f"{base}/card.html", "video_url": f"{base}/activations-10s.mp4",
        "image_url": f"{base}/frame-last.jpg", "report_url": f"{base}/report.html",
        "art_card_url": f"{base}/art.html", "art_video_url": f"{base}/art-10s.mp4", "art_style": req.style,
        "tokens": len(r["tokens"]),
        "top_neurons": [{"layer": n["layer"], "neuron": n["neuron"], "word": n["token"],
                         "strength": round(n["peak"], 1)} for n in r["neurons"][:3]],
        "seconds": round(time.time() - t0, 1),
    }


@app.api_route("/r/{run_id}/{name}", methods=["GET", "HEAD"])  # link-preview fetchers send HEAD first
def files(run_id: str, name: str):
    if name not in FILES or not run_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(404)
    path = DATA / run_id / name
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type=FILES[name], headers={"Cache-Control": "public, max-age=86400"})


@app.exception_handler(500)
def oops(_, exc):
    return JSONResponse({"detail": str(exc)}, status_code=500)
