"""Live demonstration: the full C2 pipeline on an unseen image, models loaded once.

  python scripts/demo.py                              # device and backbone chosen automatically; then type or drop image paths, one per line
  python scripts/demo.py --backbone qwen --image room.jpg --fov 66

Frames without sensor data use an assumed horizontal field of view (default 66 degrees) for the
intrinsics and no tilt correction, which the paper states as a limitation. Nothing is trained or
downloaded here; load the models before the slot with the same command.
"""
import os
import warnings

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")       # keep the terminal clean for the demo
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
import argparse
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vlmdist.geometry import format_lines, serialise_boxes
from vlmdist.parse import parse_answer
from vlmdist.perception import Perception
from vlmdist.vlm import VLM, build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["qwen", "smol"], default=None, help="default: qwen on a CUDA GPU, smol on CPU")
ap.add_argument("--device", choices=["cuda", "cpu"], default=None, help="default: cuda if available, else cpu")
ap.add_argument("--adapter", default=None, help="LoRA adapter folder to demonstrate C3")
ap.add_argument("--image", default=None)
ap.add_argument("--webcam", type=int, nargs="?", const=0, default=None, help="demo-only: take the photo with this webcam (default camera 0); in the prompt loop type w to take another")
ap.add_argument("--bf16", action="store_true", help="demo-only, CPU: bfloat16 weights (half the memory traffic; may be faster or slower)")
ap.add_argument("--max_new", type=int, default=300, help="cap on generated tokens (evaluation used 300)")
ap.add_argument("--no_page", action="store_true", help="do not write/open the results page")
ap.add_argument("--thr", type=float, default=None, help="demo-only: detector confidence threshold (the evaluation used 0.3)")
ap.add_argument("--one_per_box", action="store_true", help="demo-only: keep one class per detected box")
ap.add_argument("--fast", action="store_true", help="demo-only: smaller image for SmolVLM (faster on CPU; differs from the evaluated setting)")
ap.add_argument("--calibrate", type=float, nargs="?", const=0.729, default=None, help="demo-only: multiply predicted distances by this factor (default 0.729, fitted on SUN RGB-D validation frames)")
ap.add_argument("--serve", action="store_true", help="open a local upload page (choose a photo, press Run) instead of typing paths")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--fov", type=float, default=66.0)
ap.add_argument("--out", default="demo_out")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import torch
if a.device is None:
    a.device = "cuda" if torch.cuda.is_available() else "cpu"
if a.backbone is None:
    a.backbone = "qwen" if a.device == "cuda" else "smol"
if a.device == "cpu":
    print("CPU mode: expect tens of seconds per image. Qwen needs about 15 GB of RAM in fp32; use --backbone smol on a 16 GB laptop.")
    if a.adapter:
        sys.exit("the LoRA adapter was trained on a 4-bit base (needs CUDA); demonstrate C0-C2 on a CPU laptop")
print(f"device {a.device}, backbone {a.backbone}", flush=True)
if a.thr is not None or a.one_per_box:
    print("NOTE: demo variant (threshold / one class per box) differs from the evaluated pipeline; say so in the talk.")
try:
    from transformers.utils import logging as _hl
    _hl.set_verbosity_error()
    _hl.disable_progress_bar()
except Exception:
    pass
print("loading models (about 20 s)...", flush=True)
P, V = Perception(device=a.device), VLM(a.backbone, device=a.device, adapter=a.adapter, fast=a.fast, bf16=a.bf16)


def write_page(dest_png, img_path, name, t_perc, t_vlm, S_text, answer, entries, device, backbone, open_it=True):
    """One self-contained local HTML page (no packages, works offline): annotated photo + lists + timings."""
    import base64, html, webbrowser
    b64 = base64.b64encode(open(dest_png, "rb").read()).decode()
    variant = ("clean variant (demo-only: threshold %s, one label per box, distances x%s)" % (a.thr, a.calibrate)) if (a.thr or a.one_per_box or a.calibrate) else "standard pipeline (as evaluated)"
    supplied = {l.split(",")[0].strip() for l in S_text.splitlines() if l.strip()}
    rows = "".join(
        f"<tr{'' if e['cls'] in supplied else ' class=x'}><td>{html.escape(e['cls'])}</td><td>{e['d']:.1f} m</td><td>{e['theta']:+.0f}&deg;</td>"
        f"<td>{'' if e['cls'] in supplied else 'not in the detector list'}</td></tr>" for e in entries)
    page = f"""<!doctype html><meta charset=utf-8><title>Demo: {html.escape(name)}</title>
<style>body{{font:16px system-ui,sans-serif;margin:20px;background:#fafafa;color:#111}}
.row{{display:flex;gap:24px;flex-wrap:wrap}}img{{max-width:62vw;max-height:80vh;border:1px solid #ccc}}
pre{{background:#fff;border:1px solid #ddd;padding:10px;white-space:pre-wrap}}td,th{{padding:4px 12px;border-bottom:1px solid #ddd;text-align:left}}
.t{{color:#555}}tr.x td{{color:#b00020}}</style>
<h2>Distance-aware obstacle list (C2 pipeline, live)</h2>
<p class=t>{html.escape(name)} &middot; {html.escape(variant)} &middot; {html.escape(backbone)} on {html.escape(device)} &middot; detector + depth {t_perc:.1f} s &middot; language model {t_vlm:.1f} s</p>
<div class=row><img src="data:image/png;base64,{b64}">
<div><h3>Detected and measured (input to the model)</h3><pre>{html.escape(S_text)}</pre>
<h3>Model answer, parsed</h3><table><tr><th>object</th><th>distance</th><th>bearing</th><th></th></tr>{rows}</table>
<h3>Raw model output</h3><pre>{html.escape(answer)}</pre></div></div>"""
    out = os.path.join(os.path.dirname(dest_png), "index.html")
    open(out, "w", encoding="utf-8").write(page)
    if open_it:
        try:
            webbrowser.open("file:///" + os.path.abspath(out).replace(os.sep, "/"))
        except Exception:
            pass
    print("results page:", out)
    return out


def run(path, outdir=None):
    img = Image.open(path).convert("RGB")
    W, H = img.size
    f = (W / 2) / np.tan(np.deg2rad(a.fov / 2))
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    import time
    t0 = time.time()
    boxes = P.detect(img) if a.thr is None else P.detect(img, thr=a.thr)
    if a.one_per_box:                       # boxes of different classes that overlap almost completely are the same object
        def iou(u, v):
            ix = max(0.0, min(u[3], v[3]) - max(u[1], v[1])); iy = max(0.0, min(u[4], v[4]) - max(u[2], v[2]))
            inter = ix * iy
            return inter / (((u[3] - u[1]) * (u[4] - u[2])) + ((v[3] - v[1]) * (v[4] - v[2])) - inter + 1e-9)
        kept = []
        for b in boxes:
            if all(iou(b, k) < 0.6 for k in kept):
                kept.append(b)
        boxes = kept
    lines = serialise_boxes(P.depth(img), boxes, K, np.eye(3))
    if a.calibrate:
        lines = [dict(l, d=l["d"] * a.calibrate) for l in lines]
    t_perc = time.time() - t0
    print(f"detector + depth: {t_perc:.1f} s", flush=True)
    bright = float(np.asarray(img.convert("L")).mean())
    if bright < 50:
        print(f"WARNING: the photo is very dark (mean brightness {bright:.0f} of 255). Turn on the lights and aim at furniture; the detector needs to see objects.")
    if lines:
        clean = bool(a.thr or a.one_per_box or a.calibrate)
        # demo-only (clean variant): an answer needs about 35 tokens per listed object, so a short list cannot ramble on
        mx = min(a.max_new, 60 + 35 * len(lines)) if clean else a.max_new
        text, dt = V.generate(img, build_prompt("C3" if a.adapter else "C2", format_lines(lines)), max_new_tokens=mx)
    else:       # demo-only guard: with nothing detected the model has nothing to list and invents objects
        text, dt = "[]", 0.0
        print("No objects detected: the language model is not called (demo-only guard). Try a brighter photo showing furniture.")
    entries, ok = parse_answer(text)
    print(f"\n{path}  ({dt:.1f} s)\nS:\n{format_lines(lines)}\nVLM answer:\n{text}")
    d = ImageDraw.Draw(img)
    fs = max(16, W // 40)                    # text and lines scale with the photo so they stay readable when it is shown small
    font = None
    for fname in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            font = ImageFont.truetype(fname, fs)
            break
        except Exception:
            pass
    if font is None:
        try:
            font = ImageFont.load_default(size=fs)
        except Exception:
            font = ImageFont.load_default()
    by_box = {}
    for l in lines:
        by_box.setdefault(l["src"], []).append(l)
    for src, ls in by_box.items():          # one box, one label (a merged detector label lists several classes)
        _, x0, y0, x1, y1 = boxes[src]
        d.rectangle([x0, y0, x1, y1], outline=(255, 160, 0), width=max(3, W // 250))
        label = " / ".join(dict.fromkeys(x["cls"] for x in ls)) + f"  {ls[0]['d']:.1f} m"
        tw = d.textlength(label, font=font)
        ty = max(0, y0)
        d.rectangle([x0, ty, x0 + tw + 10, ty + fs + 8], fill=(0, 0, 0))
        d.text((x0 + 5, ty + 3), label, fill=(255, 255, 255), font=font)
    dest = os.path.join(outdir or a.out, os.path.basename(path))
    img.save(dest)
    print("annotated image:", dest)
    if not a.no_page:
        return write_page(dest, path, os.path.basename(path), t_perc, dt, format_lines(lines), text, entries, a.device, a.backbone, open_it=not a.serve)


def webcam_run():
    from vlmdist.webcam import grab
    p = grab(a.webcam or 0, a.out)
    if p:
        run(p)


def set_mode(mode):
    """The two variants of the upload page; 'clean' is demo-only and is announced on screen."""
    if mode == "clean":
        a.thr, a.one_per_box, a.calibrate = 0.4, True, 0.729
    else:
        a.thr, a.one_per_box, a.calibrate = None, False, None


if a.serve:
    from vlmdist.demo_server import serve
    serve(run, set_mode, a.port, a.out)
elif a.image:
    run(a.image)
elif a.webcam is not None:
    webcam_run()
    while input("press w + Enter for another webcam photo, or Enter to quit: ").strip().lower() == "w":
        webcam_run()
else:
    while True:
        p = input("image path, w for webcam (empty to quit): ").strip().strip("'\"")
        if not p:
            break
        if p.lower() == "w":
            a.webcam = a.webcam or 0
            webcam_run()
            continue
        run(p)
