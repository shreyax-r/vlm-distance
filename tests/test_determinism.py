"""Matching must give the same result in every Python process.

Python randomises string hashing per process, so iterating over a set of class names visits them in a different
order each run. The tie-breaking jitter is drawn from one random stream per frame, so the class order decided
which jitter each class received, and tied predictions (several objects at the same clock position) could be
matched differently from run to run. Classes are now visited in sorted order; this test runs the same frame under
several hash seeds and requires identical matches.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SNIPPET = r"""
import json, sys, zlib
import numpy as np
sys.path.insert(0, ROOT)
from vlmdist.metrics import GT, match_frame
classes = ["chair", "table", "sofa", "desk", "bed", "dresser", "bookshelf", "toilet"]
gts, preds, k = [], [], 0
for c in classes:
    for j in range(3):                                   # three objects of each class, all straight ahead
        gts.append(GT(k, c, 1.0 + j + 0.1 * len(c), 0.0)); k += 1
        preds.append(dict(cls=c, d=1.5 + j, theta=0.0))  # predictions tie on angle within each class
rng = np.random.default_rng(zlib.crc32(b"frame"))
r = match_frame("frame", "scene", gts, set(classes), preds, rng)
print(json.dumps(sorted((g, list(v)) for g, v in r.matches.items())))
""".replace("ROOT", repr(ROOT))


def run(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    return subprocess.run([sys.executable, "-c", SNIPPET], env=env, capture_output=True, text=True, check=True).stdout


def test_matching_does_not_depend_on_hash_seed():
    outs = {run(s) for s in range(8)}
    assert len(outs) == 1, "matching changed with PYTHONHASHSEED"
    assert len(json.loads(outs.pop())) == 24
