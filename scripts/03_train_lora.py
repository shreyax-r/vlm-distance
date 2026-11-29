"""Step 3. LoRA for condition C3 (rank 16, language-model attention and MLP projections only).

  python scripts/03_train_lora.py --backbone smol --smoke     # 20 samples, checks the loop and the trainable-parameter count
  python scripts/03_train_lora.py --backbone smol             # 2 epochs, 2 000 frames, 4-bit base (as in the paper)

Input: the frame plus S from PREDICTED depth. Target: the JSON list built from SENSOR boxes, keeping only
ground-truth objects matched one-to-one to a line of S (so the adapters never learn to emit an instance that
S does not contain). Loss: token cross-entropy on the target only, Eq. (1) of the paper.
The vision encoder, projector and base language model stay frozen.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from vlmdist.analysis import gts_of
from vlmdist.geometry import clock_from_bearing, format_lines
from vlmdist.metrics import match_frame
from vlmdist.selection import select_frames
from vlmdist.vlm import VLM, build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["qwen", "smol"], required=True)
ap.add_argument("--data", default="data")
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="adapters")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--n", type=int, default=2000, help="training subset of whole scenes (paper: 2000); 0 = all")
ap.add_argument("--fp16", action="store_true", help="train on an fp16 base instead of the 4-bit base the paper states")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

train = json.load(open(os.path.join(a.data, "frames_train.json")))
pp = os.path.join(a.cache, "train_perception.jsonl")
if a.smoke and os.path.exists(pp.replace(".jsonl", "_smoke.jsonl")):
    pp = pp.replace(".jsonl", "_smoke.jsonl")
    a.out = "adapters_smoke"          # a smoke adapter must never overwrite the real one
perc = {json.loads(l)["frame"]: json.loads(l) for l in open(pp)}
train = [f for f in select_frames(train, 0 if a.smoke else a.n) if f["frame"] in perc]
if not train:
    sys.exit("no training frames have cached perception: run 01_perceive.py --split train --n 2000 first")
# early-stopping split: 10% of the training scenes (prompts were frozen on a separate set, see selection.val_split)
scenes = sorted({f["scene"] for f in train})
val_scenes = set(np.random.default_rng(0).choice(scenes, size=max(1, len(scenes) // 10), replace=False))
tr = [f for f in train if f["scene"] not in val_scenes]
va = [f for f in train if f["scene"] in val_scenes]
if a.smoke:
    tr, va = tr[:20], va[:5]


def target_text(fr):
    """JSON of the ground-truth objects matched to a line of S, nearest first, 1-decimal distances."""
    lines = perc[fr["frame"]]["lines_pred"]
    preds = [dict(cls=l["cls"], d=l["d"], theta=30.0 * l["clock"]) for l in lines]
    res = match_frame(fr["frame"], fr["scene"], gts_of(fr), set(fr["classes_present"]), preds,
                      np.random.default_rng(0))
    objs = [g for g in res.gts if g.gid in res.matches]
    objs.sort(key=lambda g: g.d)
    return json.dumps({"obstacles": [dict(obj=g.cls, d=round(g.d, 1), o=clock_from_bearing(g.theta)[1]) for g in objs]})


def sample(vlm, fr):
    img = Image.open(fr["rgb"]).convert("RGB")
    S = format_lines(perc[fr["frame"]]["lines_pred"]) or "(none)"
    prompt = build_prompt("C3", S)
    ans = target_text(fr) + (vlm.processor.tokenizer.eos_token or "")
    _, x_prompt = vlm._inputs(img, prompt)
    _, x_full = vlm._inputs(img, prompt, answer=ans)
    labels = x_full["input_ids"].clone()
    labels[:, : x_prompt["input_ids"].shape[1]] = -100
    x_full["labels"] = labels
    return x_full.to(vlm.device)


vlm = VLM(a.backbone, load_4bit=not a.fp16)
from peft import LoraConfig, get_peft_model

# language-model projections only: the negative lookahead keeps the vision tower out
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=r"^(?!.*(visual|vision)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
from peft import prepare_model_for_kbit_training
if not a.fp16:
    vlm.model = prepare_model_for_kbit_training(vlm.model)
model = get_peft_model(vlm.model, cfg)
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
assert params and all(("lora" in n) for n, p in model.named_parameters() if p.requires_grad), "only LoRA weights may train"
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", enabled=vlm.device == "cuda")


def run(frames, train_mode):
    model.train(train_mode)
    total, n = 0.0, 0
    for i, fr in enumerate(frames):
        with torch.set_grad_enabled(train_mode), torch.autocast(vlm.device, dtype=torch.float16, enabled=vlm.device == "cuda"):
            loss = model(**sample(vlm, fr)).loss
        total, n = total + float(loss), n + 1
        if train_mode:
            scaler.scale(loss / a.accum).backward()
            if (i + 1) % a.accum == 0:
                scaler.step(opt), scaler.update(), opt.zero_grad()
    if train_mode and n % a.accum:      # flush the last partial accumulation group
        scaler.step(opt), scaler.update(), opt.zero_grad()
    return total / max(n, 1)


best, bad = float("inf"), 0
os.makedirs(os.path.join(a.out, a.backbone), exist_ok=True)
for ep in range(a.epochs):
    rng = np.random.default_rng(ep)
    tl = run([tr[i] for i in rng.permutation(len(tr))], True)
    vl = run(va, False)
    print(f"epoch {ep + 1}: train loss {tl:.4f}  val loss {vl:.4f}", flush=True)
    if vl < best:
        best, bad = vl, 0
        model.save_pretrained(os.path.join(a.out, a.backbone))
    else:
        bad += 1
        if bad >= 1:
            print("early stopping")
            break
json.dump(dict(best_val_loss=best, epochs_run=ep + 1, n_train=len(tr), n_val=len(va)),
          open(os.path.join(a.out, a.backbone, "training_log.json"), "w"))
