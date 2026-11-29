"""Compare the two detector prompts on validation frames (never test). Class-level agreement with the
annotated classes: which classes the detector reports vs which the sensor boxes say are present.
  python scripts/check_detector.py --n 100
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from vlmdist.perception import Perception
from vlmdist.selection import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--data", default="data")
a = ap.parse_args()
frames = load_split(a.data, "val", a.n)
P = Perception()
for name, pc, thr in (("combined @0.3", False, 0.3), ("combined @0.2", False, 0.2), ("per-class @0.3", True, 0.3),
                      ("per-class @0.4", True, 0.4), ("per-class @0.5", True, 0.5)):
    tp = fp = fn = nb = 0
    for fr in frames:
        det = P.detect(Image.open(fr["rgb"]).convert("RGB"), per_class=pc, thr=thr)
        got, want = {b[0] for b in det}, set(fr["classes_present"])
        tp += len(got & want); fp += len(got - want); fn += len(want - got); nb += len(det)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"{name:16} frames {len(frames)}  boxes/frame {nb/len(frames):.1f}  class precision {pr:.2f}  recall {rc:.2f}  F1 {2*pr*rc/max(pr+rc,1e-9):.2f}")
