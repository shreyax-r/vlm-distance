"""Frame subsets. If compute falls short, runs use a fixed random subset of whole scenes so that the
bootstrap unit is intact. The same subset is used by every script and every condition."""
import numpy as np


def select_frames(frames, n=0, seed=0):
    if not n or n >= len(frames):
        return frames
    scenes = sorted({f["scene"] for f in frames})
    order = np.random.default_rng(seed).permutation(len(scenes))
    by_scene = {}
    for f in frames:
        by_scene.setdefault(f["scene"], []).append(f)
    out = []
    for i in order:
        out += by_scene[scenes[i]]
        if len(out) >= n:
            break
    return out[:n] if len(out) >= n else out


def val_split(train_frames, n_train=2000, n_val=300, seed=0):
    """Validation frames for prompt freezing: whole scenes of the official train split that are NOT in the
    LoRA training subset select_frames(train, n_train), so freezing the prompts never touches LoRA data."""
    used = {f["scene"] for f in select_frames(train_frames, n_train, seed)}
    rest = [f for f in train_frames if f["scene"] not in used]
    return select_frames(rest, n_val, seed + 1)


def load_split(data_dir, split, n=0, smoke=False):
    """Frames for a script. split is 'train', 'test' or 'val' (val = held-out train scenes, see val_split)."""
    import json
    import os
    if split == "val":
        tr = json.load(open(os.path.join(data_dir, "frames_train.json")))
        v = val_split(tr)
        return v[:5] if smoke else (v[:n] if n else v)
    frames = json.load(open(os.path.join(data_dir, f"frames_{split}.json")))
    return select_frames(frames, 5 if smoke else n)
