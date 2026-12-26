"""Vehicle speed from video: time each vehicle between two lines a measured distance apart.

This needs a tape measure, not a camera calibration. Put the lines where wheels touch the road,
10 m or more apart: over a short gap, a one-frame error matters more.
"""
import numpy as np

from .conflicts import resample


def crossing_time(t, points, line):
    """When a path first crosses a line segment, or None."""
    a, b = np.asarray(line, float)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    side = cross(b - a, points - a)
    for i in np.flatnonzero((side[:-1] < 0) != (side[1:] < 0)):
        k = side[i] / (side[i] - side[i + 1])
        p = points[i] + k * (points[i + 1] - points[i])
        if 0 <= (p - a) @ (b - a) <= (b - a) @ (b - a):
            return float(t[i] + k * (t[i + 1] - t[i]))
    return None


def join_broken(tracks, max_gap=1.0):
    """Reconnect a track that was lost and picked up again where its motion says it should be.

    The new track often starts just before the old one ends, so a short overlap is allowed too.
    """
    left, out = sorted((t for t in tracks if t["kind"] != "pedestrian"), key=lambda t: t["t"][0]), []
    centre = lambda b: np.array([(b[0] + b[2]) / 2, b[3]])
    while left:
        tr = left.pop(0)
        while True:
            late = tr["t"] >= tr["t"][-1] - 0.5
            t, p = tr["t"][late], np.array([centre(b) for b in tr["boxes"][late]])
            if len(t) < 3:
                break
            velocity, width = (p[-1] - p[0]) / (t[-1] - t[0]), np.ptp(tr["boxes"][-1][[0, 2]])
            miss = lambda n: np.linalg.norm(p[-1] + velocity * (n["t"][0] - t[-1]) - centre(n["boxes"][0]))
            near = [n for n in left if n["kind"] == tr["kind"] and abs(n["t"][0] - t[-1]) <= max_gap
                    and n["t"][-1] > t[-1] and miss(n) < 0.5 * width]
            if not near:
                break
            n = min(near, key=miss)
            left = [x for x in left if x is not n]
            new = n["t"] > t[-1]
            tr = {**tr, "t": np.r_[tr["t"], n["t"][new]], "boxes": np.r_[tr["boxes"], n["boxes"][new]]}
        out.append(tr)
    return out


def passes(tracks, gate, metres):
    """Speed in km/h of every vehicle and two-wheeler that crosses both lines."""
    out = []
    for tr in join_broken(tracks):
        t, b = resample(tr)
        wheels = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
        t1, t2 = (crossing_time(t, wheels, line) for line in gate)
        if t1 is not None and t2 is not None and t1 != t2:
            out.append(dict(time=round(max(t1, t2), 2), vehicle=tr["id"], kind=tr["kind"],
                            speed=round(3.6 * metres / abs(t2 - t1), 1)))
    return sorted(out, key=lambda p: p["time"])
