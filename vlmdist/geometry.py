"""Geometry shared by the serialiser (predictions) and the ground truth (sensor boxes).

Frame: gravity-aligned "upright" frame of the SUN RGB-D toolbox, origin at the camera,
X right, Y forward, Z up. Distances are horizontal, so camera height does not matter.
"""
import numpy as np

CLASSES = ["bed", "table", "sofa", "chair", "toilet", "desk", "dresser",
           "night stand", "bookshelf", "bathtub"]

MIN_RANGE, MAX_RANGE = 0.5, 6.0


def wrap_deg(a):
    """Wrap an angle difference to (-180, 180]."""
    a = (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0
    return np.where(a == -180.0, 180.0, a)


def pixel_to_upright(u, v, z, K, Rtilt):
    """Pixel (u, v) with depth z (metres along the optical axis) -> upright (X, Y, Z)."""
    x = (u - K[0, 2]) * z / K[0, 0]
    up = -(v - K[1, 2]) * z / K[1, 1]
    return np.asarray(Rtilt, dtype=float) @ np.array([x, z, up])


def horizontal_polar(P):
    """Upright point -> (horizontal distance in m, bearing in degrees, 0 = straight ahead)."""
    return float(np.hypot(P[0], P[1])), float(np.degrees(np.arctan2(P[0], P[1])))


def clock_from_bearing(theta_deg):
    """Signed integer c = round(theta / 30) clipped to [-5, 6]; hour = 12 for 0, 11 for -1, 1 for +1."""
    c = int(np.clip(round(theta_deg / 30.0), -5, 6))
    hour = c % 12 or 12
    return c, hour


def bearing_from_clock_hour(hour):
    """Clock hour 1..12 -> signed angle in degrees (12 -> 0, 11 -> -30, 1 -> +30, 6 -> 180)."""
    hour = int(hour)
    if not 1 <= hour <= 12:
        raise ValueError(hour)
    c = hour if hour <= 6 else hour - 12
    return 30.0 * c


def central_region(box2d, area_fraction=0.5):
    """Central sub-box holding `area_fraction` of the box area (each side scaled by sqrt)."""
    x0, y0, x1, y1 = box2d
    s = np.sqrt(area_fraction)
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * s, (y1 - y0) / 2 * s
    return cx - hw, cy - hh, cx + hw, cy + hh


def box_depth(depth, box2d, area_fraction=0.5):
    """Median valid depth over the central part of a 2D box, or None if no valid pixel."""
    H, W = depth.shape
    x0, y0, x1, y1 = central_region(box2d, area_fraction)
    xa, xb = int(max(0, np.floor(x0))), int(min(W, np.ceil(x1)))
    ya, yb = int(max(0, np.floor(y0))), int(min(H, np.ceil(y1)))
    if xb <= xa or yb <= ya:
        return None
    patch = depth[ya:yb, xa:xb]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else None


def serialise_boxes(depth, boxes, K, Rtilt, max_lines=8, max_range=MAX_RANGE, area_fraction=0.5):
    """The depth-grounded serialiser (Sec. 3.2).

    boxes: list of (cls, x0, y0, x1, y1) 2D detections. Returns up to `max_lines` dicts, nearest first,
    each {cls, d, theta, clock, hour, src} where src indexes into `boxes`.
    """
    lines = []
    for k, (cls, x0, y0, x1, y1) in enumerate(boxes):
        z = box_depth(depth, (x0, y0, x1, y1), area_fraction)
        if z is None:
            continue
        P = pixel_to_upright((x0 + x1) / 2, (y0 + y1) / 2, z, K, Rtilt)
        d, theta = horizontal_polar(P)
        if d > max_range:
            continue
        c, hour = clock_from_bearing(theta)
        lines.append(dict(cls=cls, d=d, theta=theta, clock=c, hour=hour, src=k))
    lines.sort(key=lambda r: r["d"])
    return lines[:max_lines]


def format_lines(lines, with_distance=True):
    """Text block S (with distances) or S- (class and clock position only)."""
    out = []
    for r in lines:
        if with_distance:
            out.append(f"{r['cls']}, {r['d']:.1f} m, {r['hour']} o'clock")
        else:
            out.append(f"{r['cls']}, {r['hour']} o'clock")
    return "\n".join(out)


def gt_front_distance(centre_xy, axes_xy, half_xy):
    """Ground-truth horizontal distance to the box's front surface along the camera-to-centre ray.

    centre_xy: (2,) box centre (X, Y). axes_xy: (2, 2) rows are the unit horizontal box axes.
    half_xy: (2,) half sizes along those axes. Returns (distance, bearing_deg of the centre).
    Distance is 0 if the camera is inside the footprint.
    """
    c = np.asarray(centre_xy, dtype=float)
    R = np.asarray(axes_xy, dtype=float)
    h = np.asarray(half_xy, dtype=float)
    dist_c = float(np.hypot(*c))
    theta = float(np.degrees(np.arctan2(c[0], c[1])))
    if dist_c < 1e-9:
        return 0.0, theta
    direction = R @ (c / dist_c)
    origin = R @ (-c)
    tmin, tmax = -np.inf, np.inf
    for i in range(2):
        if abs(direction[i]) < 1e-12:
            if abs(origin[i]) > h[i]:
                return dist_c, theta  # degenerate, cannot happen for a ray aimed at the centre
            continue
        t1, t2 = (-h[i] - origin[i]) / direction[i], (h[i] - origin[i]) / direction[i]
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmin <= 0:
        return 0.0, theta
    return float(tmin), theta
