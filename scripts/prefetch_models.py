"""Download every model the demo needs into the local Hugging Face cache (run once, with internet, BEFORE the
demo slot). Afterwards the demo runs with HF_HUB_OFFLINE=1 and needs no network.

  python scripts/prefetch_models.py --backbone smol        # CPU laptop: detector + depth + SmolVLM2
  python scripts/prefetch_models.py --backbone qwen        # GPU machine: detector + depth + Qwen2.5-VL (about 7 GB)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download

from vlmdist.perception import DEPTH_MODEL, DET_MODEL
from vlmdist.vlm import BACKBONES

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["qwen", "smol", "both"], default="smol")
a = ap.parse_args()
names = [DET_MODEL, DEPTH_MODEL] + [BACKBONES[b] for b in (["qwen", "smol"] if a.backbone == "both" else [a.backbone])]
for n in names:
    print("downloading", n, flush=True)
    snapshot_download(n, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py", "*.tiktoken"])
print("all models cached")
