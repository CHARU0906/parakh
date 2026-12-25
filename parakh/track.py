"""Follow road users from frame to frame (constant velocity + overlap matching, after ByteTrack)."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import TWO_WHEELERS, class_name

RIDER_SPEED = 2.0    # body heights per second


def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(br - tl, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def kind(cls):
    n = class_name(cls)
    return "pedestrian" if n == "person" else "two-wheeler" if n in TWO_WHEELERS else "vehicle"


class Tracker:
    def __init__(self, high=0.4, max_lost=1.0):
        self.high, self.max_lost, self.live, self.tracks = high, max_lost, [], []

    def update(self, t, dets):
        for tr in self.live:
            tr["pred"] = tr["box"] + tr["vel"] * (t - tr["t"][-1])
        strong, weak = dets[dets[:, 4] >= self.high], dets[dets[:, 4] < self.high]
        free, left = self._match(t, self.live, strong, 0.2)
        self._match(t, [tr for tr in free if tr["n"] >= 3], weak, 0.4)
        for d in left:
            self.live.append(dict(box=d[:4].copy(), vel=np.zeros(4), pred=d[:4], t=[t], boxes=[d[:4].copy()],
                                  votes={kind(d[5]): d[4]}, n=1))
            self.tracks.append(self.live[-1])
        self.live = [tr for tr in self.live if t - tr["t"][-1] <= self.max_lost]

    def _match(self, t, tracks, dets, min_iou):
        if not tracks or not len(dets):
            return tracks, dets
        sim = iou(np.array([tr["pred"] for tr in tracks]), dets)
        for i, tr in enumerate(tracks):                      # discourage switching type
            main = max(tr["votes"], key=tr["votes"].get)
            sim[i] *= [1.0 if kind(d[5]) == main else 0.6 for d in dets]
        rows, cols = linear_sum_assignment(-sim)
        used_t, used_d = set(), set()
        for r, c in zip(rows, cols):
            if sim[r, c] < min_iou:
                continue
            tr, d = tracks[r], dets[c]
            dt = max(t - tr["t"][-1], 1e-3)
            tr["vel"] = 0.8 * tr["vel"] + 0.2 * (d[:4] - tr["box"]) / dt if tr["n"] > 1 else (d[:4] - tr["box"]) / dt
            tr["box"] = d[:4].copy()
            tr["t"].append(t), tr["boxes"].append(d[:4].copy())
            tr["votes"][kind(d[5])] = tr["votes"].get(kind(d[5]), 0) + d[4]
            tr["n"] += 1
            used_t.add(r), used_d.add(c)
        return [tr for i, tr in enumerate(tracks) if i not in used_t], dets[[i for i in range(len(dets)) if i not in used_d]]

    def result(self, min_seconds=0.7):
        out = []
        for tr in self.tracks:
            if tr["n"] >= 5 and tr["t"][-1] - tr["t"][0] >= min_seconds:
                t, boxes, main = np.array(tr["t"]), np.array(tr["boxes"]), max(tr["votes"], key=tr["votes"].get)
                if main == "pedestrian" and heights_per_second(t, boxes) > RIDER_SPEED:
                    main = "two-wheeler"                     # seen from above, a bike hides under its rider
                out.append(dict(id=len(out) + 1, kind=main, t=t, boxes=boxes))
        return out


def heights_per_second(t, boxes):
    """Median speed in body heights per second. Walking is about 0.8 and jogging about 1.6."""
    foot = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    k = max(1, int(0.5 / np.median(np.diff(t))))             # compare positions half a second apart
    if len(t) <= k:
        return 0.0
    d = np.linalg.norm(foot[k:] - foot[:-k], axis=1) / (t[k:] - t[:-k])
    return float(np.median(d) / np.median(boxes[:, 3] - boxes[:, 1]))
