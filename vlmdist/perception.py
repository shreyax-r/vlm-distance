"""Frozen perception: Depth Anything V2 (metric, indoor) and Grounding DINO. Needs a GPU for speed.

Written against Hugging Face transformers >= 4.50. Not run in the workspace this was written in;
`scripts/01_perceive.py --smoke` runs 5 frames and prints what it produced.
"""
import torch
from PIL import Image

from .geometry import CLASSES
from .parse import canonical_class

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"   # ViT-B, metric indoor
DET_MODEL = "IDEA-Research/grounding-dino-base"
DET_THRESHOLD = 0.3   # fixed, never tuned on the test split


class Perception:
    def __init__(self, device="cuda"):
        from transformers import (AutoImageProcessor, AutoModelForDepthEstimation,
                                  AutoModelForZeroShotObjectDetection, AutoProcessor)
        self.device = device
        dt = torch.float32   # fp32 avoids Grounding DINO dtype errors; the models are small enough
        self.dp = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.dm = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, torch_dtype=dt).to(device).eval()
        self.gp = AutoProcessor.from_pretrained(DET_MODEL)
        self.gm = AutoModelForZeroShotObjectDetection.from_pretrained(DET_MODEL, torch_dtype=dt).to(device).eval()
        self.prompt = ". ".join(CLASSES) + "."
        self.dt = dt

    @torch.no_grad()
    def depth(self, img: Image.Image):
        """Metric depth in metres at the image's own resolution (so the intrinsics are unchanged)."""
        x = self.dp(images=img, return_tensors="pt").to(self.device)
        x["pixel_values"] = x["pixel_values"].to(self.dt)
        out = self.dm(**x).predicted_depth
        out = torch.nn.functional.interpolate(out[:, None].float(), size=img.size[::-1],
                                              mode="bicubic", align_corners=False)[0, 0]
        return out.cpu().numpy()

    def _post(self, out, ids, sizes, thr=DET_THRESHOLD):
        kw = dict(target_sizes=sizes)
        try:
            return self.gp.post_process_grounded_object_detection(out, ids, threshold=thr,
                                                                  text_threshold=thr, **kw)
        except TypeError:  # older argument names
            return self.gp.post_process_grounded_object_detection(out, ids, box_threshold=thr,
                                                                  text_threshold=thr, **kw)

    @torch.no_grad()
    def detect(self, img: Image.Image, per_class=False, thr=DET_THRESHOLD, return_scores=False):
        """List of (class, x0, y0, x1, y1) for the ten classes, confidence >= 0.3.

        per_class=True (default) sends one query per class, batched in a single forward pass, so the detector
        cannot merge class names into one label ("bed sofa") and drop the box. per_class=False is the
        single combined prompt, kept only to compare the two on validation frames."""
        if not per_class:
            x = self.gp(images=img, text=self.prompt, return_tensors="pt").to(self.device)
            x["pixel_values"] = x["pixel_values"].to(self.dt)
            res = self._post(self.gm(**x), x["input_ids"], [img.size[::-1]], thr)[0]
            labels = res.get("text_labels", res.get("labels"))
            boxes = []
            for lab, b, sc in zip(labels, res["boxes"].float().cpu().numpy(), res["scores"].float().cpu().numpy()):
                cls = canonical_class(lab)
                if cls is not None:
                    boxes.append((cls, *[float(v) for v in b]) + ((float(sc),) if return_scores else ()))
            return boxes
        boxes = []
        for i in range(0, len(CLASSES), 2):      # two classes per forward pass: bounded GPU memory
            sub = CLASSES[i:i + 2]
            x = self.gp(images=[img] * len(sub), text=[c + "." for c in sub], return_tensors="pt", padding=True).to(self.device)
            x["pixel_values"] = x["pixel_values"].to(self.dt)
            res = self._post(self.gm(**x), x["input_ids"], [img.size[::-1]] * len(sub), thr)
            for cls, r in zip(sub, res):
                for b in r["boxes"].float().cpu().numpy():
                    boxes.append((cls, *[float(v) for v in b]))
        return boxes
