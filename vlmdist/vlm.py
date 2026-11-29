"""The two VLM backbones and the prompts for conditions C0 to C3 and C5.

Prompts are part of the method: they are frozen on the validation split (10% of train) before
any test frame is scored. Do not edit them after that.
"""
import time

import torch
from PIL import Image


BACKBONES = {
    "qwen": "Qwen/Qwen2.5-VL-3B-Instruct",
    "smol": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
}

from .prompts import BASE, PROMPTS, build_prompt  # noqa: F401  (re-exported)


class VLM:
    def __init__(self, name, device="cuda", adapter=None, load_4bit=False, fast=False, bf16=False):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.name, self.device = name, device
        dt = torch.float16 if device == "cuda" else (torch.bfloat16 if bf16 else torch.float32)
        kw = {"max_pixels": 512 * 28 * 28} if name == "qwen" else {}
        if fast and name == "smol":      # demo-only speed-up: one 384-px view instead of many tiles (NOT what the paper evaluated)
            kw = {"do_image_splitting": False, "size": {"longest_edge": 384}}
        self.processor = AutoProcessor.from_pretrained(BACKBONES[name], **kw)
        if load_4bit:   # base weights in 4-bit NF4 for LoRA training (needs bitsandbytes)
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt)
            self.model = AutoModelForImageTextToText.from_pretrained(
                BACKBONES[name], quantization_config=q, torch_dtype=dt, device_map={"": 0}).eval()
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(BACKBONES[name], torch_dtype=dt).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)          # frozen in every condition
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()

    def _inputs(self, img, prompt, answer=None):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        return text, self.processor(text=[text + (answer or "")], images=[img], return_tensors="pt")

    @torch.no_grad()
    def generate(self, img: Image.Image, prompt: str, max_new_tokens=300):
        """Greedy decoding. Returns (text, seconds)."""
        _, x = self._inputs(img, prompt)
        x = x.to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(**x, do_sample=False, max_new_tokens=max_new_tokens)
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return self.processor.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip(), dt
