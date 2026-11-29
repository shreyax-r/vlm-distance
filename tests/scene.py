"""Procedural indoor scene: RGB + exact depth + object boxes. Original illustration material (no dataset images)."""
import numpy as np
from scipy.ndimage import gaussian_filter

W, H = 480, 360
FOV = 66.0
CAM_Y = 1.5
OBJS = [  # name, cx, cz, half-x, height, half-z, base colour
    ("chair", -0.65, 2.6, 0.22, 0.95, 0.22, (0.80, 0.42, 0.18)),
    ("table", 1.05, 3.5, 0.55, 0.75, 0.35, (0.35, 0.50, 0.78)),
    ("sofa", 0.15, 5.9, 0.95, 0.90, 0.40, (0.62, 0.30, 0.45)),
]

def render(seed=3):
    rng = np.random.default_rng(seed)
    f = (W / 2) / np.tan(np.deg2rad(FOV / 2))
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - W / 2) / f, -(v - H / 2) / f, np.ones_like(u)], -1)  # z=1 plane
    o = np.array([0, CAM_Y, 0.0])
    tbest = np.full((H, W), np.inf); col = np.zeros((H, W, 3)); oid = -np.ones((H, W), int)
    def upd(t, c, k, mask=None):
        nonlocal tbest, col, oid
        m = (t > 0) & (t < tbest)
        if mask is not None: m &= mask
        tbest = np.where(m, t, tbest); col = np.where(m[..., None], c, col); oid = np.where(m, k, oid)
    # room planes: floor y=0, ceiling y=3, walls x=+-2.6, back z=7
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (0 - o[1]) / d[..., 1]; p = o + d * t[..., None]
        plank = (np.floor(p[..., 0] / 0.22) % 2) * 0.06
        grain = 0.04 * np.sin(p[..., 2] * 9 + p[..., 0] * 2)
        fl = np.stack([0.55 + plank + grain, 0.40 + plank + grain, 0.27 + plank / 2], -1)
        upd(t, fl, -2, (np.abs(p[..., 0]) < 2.6) & (p[..., 2] < 7))
        t = (3 - o[1]) / d[..., 1]; upd(t, np.full((H, W, 3), 0.86), -3)
        for sx, c in ((-2.6, (0.72, 0.78, 0.74)), (2.6, (0.80, 0.77, 0.70))):
            t = (sx - o[0]) / d[..., 0]; p = o + d * t[..., None]
            upd(t, np.broadcast_to(np.array(c) * (0.92 + 0.04 * np.sin(p[..., 2] * 3)[..., None]), (H, W, 3)), -4,
                (p[..., 2] < 7) & (p[..., 1] > 0) & (p[..., 1] < 3))
        t = (7 - o[2]) / d[..., 2]; p = o + d * t[..., None]
        upd(t, np.broadcast_to(np.array((0.84, 0.82, 0.78)), (H, W, 3)), -5, (np.abs(p[..., 0]) < 2.6) & (p[..., 1] > 0) & (p[..., 1] < 3))
        for k, (n, cx, cz, hx, hy, hz, c) in enumerate(OBJS):
            lo = np.array([cx - hx, 0, cz - hz]); hi = np.array([cx + hx, hy, cz + hz])
            t1 = (lo - o) / d; t2 = (hi - o) / d
            tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
            tin = tn.max(-1); tout = tf.min(-1); ax = tn.argmax(-1)
            hit = (tin < tout) & (tin > 0)
            shade = np.where(ax == 1, 1.0, np.where(ax == 0, 0.72, 0.85))
            p = o + d * tin[..., None]
            tex = 1 + 0.05 * np.sin(p[..., 0] * 40 + p[..., 2] * 25)
            cc = np.array(c)[None, None, :] * (shade * tex)[..., None]
            upd(tin, cc, k, hit)
    img = np.clip(col, 0, 1)
    # vignette + sensor-like noise + slight blur for photographic feel
    yy, xx = np.mgrid[0:H, 0:W]; r = np.hypot((xx - W / 2) / W, (yy - H / 2) / H)
    img = img * (1 - 0.35 * r[..., None] ** 2) + rng.normal(0, 0.012, img.shape)
    img = np.stack([gaussian_filter(img[..., i], 0.7) for i in range(3)], -1)
    depth = tbest  # z-depth (d has z=1)
    depth[~np.isfinite(depth)] = 7.0
    return np.clip(img, 0, 1), depth, oid, f

def boxes_2d(f):
    out = []
    for n, cx, cz, hx, hy, hz, c in OBJS:
        pts = [(cx + sx * hx, y, cz + sz * hz) for sx in (-1, 1) for sz in (-1, 1) for y in (0, hy)]
        us = [W / 2 + f * px / pz for px, py, pz in pts]; vs = [H / 2 - f * (py - CAM_Y) / pz for px, py, pz in pts]
        out.append((n, max(min(us), 0), max(min(vs), 0), min(max(us), W), min(max(vs), H), cx, cz))
    return out

def predicted_depth(depth, seed=5):
    """Illustrative stand-in for a monocular metric depth network: smooth multiplicative error + blur."""
    rng = np.random.default_rng(seed)
    low = gaussian_filter(rng.normal(0, 1, depth.shape), 40); low = low / np.abs(low).max() * 0.07
    return gaussian_filter(depth * (1 + low), 1.2)

if __name__ == "__main__":
    img, dep, oid, f = render()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); ax[0].imshow(img); ax[1].imshow(predicted_depth(dep), cmap="turbo"); plt.savefig("scene_preview.png", dpi=80)
    for b in boxes_2d(f): print(b)
