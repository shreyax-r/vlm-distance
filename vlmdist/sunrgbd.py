"""SUN RGB-D loading from the official toolbox files.

NOT TESTED AGAINST THE REAL RELEASE in the workspace this was written in (no dataset access).
Run `python scripts/00_prepare.py --check` first: it prints counts that must match the paper
(5 285 train, 5 050 test) and the sensor-depth floor, and fails loudly if the layout differs.

Expected layout (download from https://rgbd.cs.princeton.edu/):
  <root>/SUNRGBD/...                                  images and depth, per sensor
  <root>/SUNRGBDtoolbox/Metadata/SUNRGBDMeta3DBB_v2.mat   per-image K, Rtilt, 3D boxes
  <root>/SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat     official split
"""
import os

import numpy as np
import scipy.io as sio
from PIL import Image

from .geometry import CLASSES, MAX_RANGE, MIN_RANGE, gt_front_distance
from .metrics import GT

CLASS_FIX = {"night_stand": "night stand"}


def _tail(path):
    """Path relative to the SUNRGBD folder, whatever prefix the toolbox stored."""
    p = str(path).replace("\\", "/")
    i = p.find("SUNRGBD/")
    return (p[i + len("SUNRGBD/"):] if i != -1 else p).strip("/")


def scene_id(seq):
    """Frames that share a scene share an id (bootstrap unit). SUN3D sequences hold many frames
    under one scene name; elsewhere every folder is its own scene. Check against the release."""
    parts = seq.split("/")
    if "sun3ddata" in parts:
        return "/".join(parts[: parts.index("sun3ddata") + 2])
    return seq


def read_depth(path, hole_filled=True):
    """Metres, 0 where invalid. Undo the toolbox's 3-bit rotation of the 16-bit PNG."""
    if hole_filled:
        alt = path.replace(os.sep + "depth" + os.sep, os.sep + "depth_bfx" + os.sep)
        path = alt if os.path.exists(alt) else path
    d = np.array(Image.open(path)).astype(np.uint16)
    d = ((d >> 3) | (d << 13)).astype(np.uint16)
    m = d.astype(np.float32) / 1000.0
    m[m > 8.0] = 0.0
    return m


def horizontal_fov_half(K, width):
    return float(np.degrees(np.arctan2(width / 2.0, K[0, 0])))


def objects_to_gt(objs, K, width, centres=None, boxes=None):
    """3D annotation structs -> (list[GT] in range and field of view, set of annotated classes)."""
    half_fov = horizontal_fov_half(K, width)
    gts, present = [], set()
    for o in np.atleast_1d(objs):
        if not hasattr(o, "classname"):
            continue
        cls = CLASS_FIX.get(str(o.classname), str(o.classname)).lower()
        if cls not in CLASSES:
            continue
        present.add(cls)
        basis, coeffs = np.asarray(o.basis, float).reshape(3, 3), np.asarray(o.coeffs, float).reshape(3)
        centre = np.asarray(o.centroid, float).reshape(3)
        horiz = np.argsort(np.abs(basis[:, 2]))[:2]          # the two axes closest to the ground plane
        axes = basis[horiz][:, :2]
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        d, theta = gt_front_distance(centre[:2], axes, coeffs[horiz])
        if MIN_RANGE <= d <= MAX_RANGE and abs(theta) <= half_fov:
            gts.append(GT(len(gts), cls, d, theta))
            if centres is not None:
                centres.append([float(c) for c in centre])
            if boxes is not None:
                boxes.append(dict(c=[float(v) for v in centre], basis=basis.tolist(), h=[float(v) for v in coeffs]))
    return gts, present


def load_frames(root, split):
    """Yield dicts with everything needed downstream for the official 'train' or 'test' split."""
    tb = os.path.join(root, "SUNRGBDtoolbox")
    meta = sio.loadmat(os.path.join(tb, "Metadata", "SUNRGBDMeta3DBB_v2.mat"),
                       squeeze_me=True, struct_as_record=False)["SUNRGBDMeta"]
    sp = sio.loadmat(os.path.join(tb, "traintestSUNRGBD", "allsplit.mat"), squeeze_me=True)
    wanted = {_tail(p) for p in sp["alltrain" if split == "train" else "alltest"]}
    for m in meta:
        seq = _tail(m.sequenceName) if hasattr(m, "sequenceName") else _tail(os.path.dirname(os.path.dirname(m.depthpath)))
        if seq not in wanted:
            continue
        rgb = os.path.join(root, "SUNRGBD", _tail(m.rgbpath))
        dep = os.path.join(root, "SUNRGBD", _tail(m.depthpath))
        K, Rt = np.asarray(m.K, float).reshape(3, 3), np.asarray(m.Rtilt, float).reshape(3, 3)
        width = Image.open(rgb).size[0]
        centres, boxes = [], []
        gts, present = objects_to_gt(m.groundtruth3DBB if hasattr(m, "groundtruth3DBB") else [], K, width, centres, boxes)
        yield dict(centres=centres, boxes=boxes, frame=seq, scene=scene_id(seq), rgb=rgb, depth=dep, K=K.tolist(), Rtilt=Rt.tolist(),
                   gts=[[g.cls, g.d, g.theta] for g in gts], classes_present=sorted(present))


def project_centre(centre, K, Rtilt):
    """Upright point -> (u, v, z): exact inverse of geometry.pixel_to_upright."""
    x, z, up = np.asarray(Rtilt, float).T @ np.asarray(centre, float)
    return K[0, 2] + K[0, 0] * x / z, K[1, 2] - K[1, 1] * up / z, z


def convention_errors(frames, depth_of, n=300):
    """Independent check of the ground-truth coordinate convention. Projects each annotated box centre into
    the image, reads the SENSOR depth there and compares the horizontal distance of that surface point with
    the ground-truth front-surface distance. Returns relative errors; if the convention (axes, tilt, units)
    is wrong they are large (typically >50%), if right the median is a few per cent."""
    from .geometry import horizontal_polar, pixel_to_upright
    errs = []
    for fr in frames:
        if len(errs) >= n:
            break
        if not fr.get("centres"):
            continue
        K, Rt = np.array(fr["K"]), np.array(fr["Rtilt"])
        dep = depth_of(fr)
        for (cls, d, th), c in zip(fr["gts"], fr["centres"]):
            u, v, z = project_centre(c, K, Rt)
            if not (z > 0.1 and 5 <= u < dep.shape[1] - 5 and 5 <= v < dep.shape[0] - 5):
                continue
            patch = dep[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]
            patch = patch[patch > 0]
            if patch.size < 5:
                continue
            P = pixel_to_upright(u, v, float(np.median(patch)), K, Rt)
            errs.append(abs(horizontal_polar(P)[0] - d) / d)
    return errs


def inside_fraction(frames, depth_of, n=500, margin=0.3):
    """Sharper convention check. Project each annotated box centre into the image, back-project the SENSOR
    depth found there to the upright frame, and test whether that 3D point lies inside the annotated box
    (grown by `margin` m). Right axes, tilt and units: most points fall inside (occlusion and the box not being
    tight cost some). Wrong convention: almost none do. Returns (fraction inside, number tested)."""
    from .geometry import pixel_to_upright
    hit = tot = 0
    for fr in frames:
        if tot >= n:
            break
        K, Rt = np.array(fr["K"]), np.array(fr["Rtilt"])
        dep = None
        for b in fr.get("boxes", []):
            u, v, z = project_centre(b["c"], K, Rt)
            if dep is None:
                dep = depth_of(fr)
            if not (z > 0.1 and 5 <= u < dep.shape[1] - 5 and 5 <= v < dep.shape[0] - 5):
                continue
            patch = dep[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]
            patch = patch[patch > 0]
            if patch.size < 5:
                continue
            P = pixel_to_upright(u, v, float(np.median(patch)), K, Rt)
            local = np.array(b["basis"]) @ (P - np.array(b["c"]))
            tot += 1
            hit += bool(np.all(np.abs(local) <= np.array(b["h"]) + margin))
    return (hit / tot if tot else float("nan")), tot
