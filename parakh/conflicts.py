"""Find near-misses: a pedestrian and a vehicle using the same patch of road moments apart.

The time between one leaving a spot and the other reaching it is the post-encroachment
time (PET, Allen et al. 1978). It needs no camera calibration, because both users are
compared at the same image position.
"""
import numpy as np

NEAR_MISS = 1.5      # seconds
STANDING = 0.3       # body heights per second; walking is about 0.8
MAX_BLOCKED = 0.10   # refuse a camera when vehicles hide people more often than this


def blocked_view(tracks, step=0.5):
    """Share of the time pedestrians are at least 30% covered by a vehicle's box.

    It was 2-5% in our three hand-labelled clips and 19% at Cuttack, where most flagged
    near-misses were false. The 10% limit sits between them and rests on only four clips.
    """
    hidden = seen = 0
    if not tracks:
        return 0.0
    for t in np.arange(min(tr["t"][0] for tr in tracks), max(tr["t"][-1] for tr in tracks), step):
        now = [(tr["kind"], [np.interp(t, tr["t"], tr["boxes"][:, i]) for i in range(4)])
               for tr in tracks if tr["t"][0] <= t <= tr["t"][-1]]
        cars = [b for k, b in now if k != "pedestrian"]
        for k, p in now:
            if k == "pedestrian":
                area = (p[2] - p[0]) * (p[3] - p[1])
                seen += 1
                hidden += any(min(p[2], v[2]) > max(p[0], v[0]) and min(p[3], v[3]) > max(p[1], v[1]) and
                              (min(p[2], v[2]) - max(p[0], v[0])) * (min(p[3], v[3]) - max(p[1], v[1])) > 0.3 * area
                              for v in cars)
    return hidden / max(seen, 1)


def resample(track, step=0.1):
    t = np.arange(track["t"][0], track["t"][-1] + 1e-6, step)
    b = np.stack([np.interp(t, track["t"], track["boxes"][:, i]) for i in range(4)], 1)
    k = min(5, len(t) // 2 * 2 - 1)
    if k >= 3:                                               # light smoothing removes box jitter
        pad = np.pad(b, ((k // 2, k // 2), (0, 0)), mode="edge")
        b = np.stack([np.convolve(pad[:, i], np.ones(k) / k, "valid") for i in range(4)], 1)
    return t, b


def moved(boxes):
    """Distance travelled, in body heights (pedestrians) or box widths (vehicles)."""
    c = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    return np.linalg.norm(c.max(0) - c.min(0))


def is_walking(track):
    return moved(track["boxes"]) > np.median(track["boxes"][:, 3] - track["boxes"][:, 1])


def walking_times(track, step=0.5):
    """The half-seconds a pedestrian spends moving. Waiting is left out: a refuge island where people
    stand longer would otherwise lower the near-miss rate without making anyone safer."""
    t = np.arange(track["t"][0], track["t"][-1], step)
    if len(t) < 2:
        return t[:0]
    b = np.stack([np.interp(t, track["t"], track["boxes"][:, i]) for i in range(4)], 1)
    foot = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    speed = np.linalg.norm(np.diff(foot, axis=0), axis=1) / step / np.median(b[:, 3] - b[:, 1])
    return t[:-1][speed > STANDING]


def encounters(tracks, max_pet=5.0, zone=None):
    """All pedestrian/vehicle encounters with PET up to max_pet seconds, closest moment only."""
    import cv2
    walkers = [(p, *resample(p)) for p in tracks if p["kind"] == "pedestrian" and is_walking(p)]
    movers = []
    for v in tracks:
        if v["kind"] != "pedestrian" and moved(v["boxes"]) > 0.5 * np.median(v["boxes"][:, 2] - v["boxes"][:, 0]):
            movers.append((v, *resample(v)))
    out = []
    for p, pt, pb in walkers:
        foot = np.c_[(pb[:, 0] + pb[:, 2]) / 2, pb[:, 3]]
        if zone is not None:
            ok = np.array([cv2.pointPolygonTest(np.float32(zone), (float(x), float(y)), False) >= 0 for x, y in foot])
            foot, pt_ = foot[ok], pt[ok]
        else:
            pt_ = pt
        for v, vt, vb in movers:
            if not len(foot) or vt[0] - pt_[-1] > max_pet or pt_[0] - vt[-1] > max_pet:
                continue
            w, h = vb[:, 2] - vb[:, 0], vb[:, 3] - vb[:, 1]
            # the part of the box that touches the road: its lower half, slightly narrowed
            inside = ((foot[:, None, 0] > vb[None, :, 0] + 0.1 * w) & (foot[:, None, 0] < vb[None, :, 2] - 0.1 * w) &
                      (foot[:, None, 1] > vb[None, :, 1] + 0.5 * h) & (foot[:, None, 1] < vb[None, :, 3]))
            if not inside.any():
                continue
            gap = np.where(inside, np.abs(vt[None] - pt_[:, None]), np.inf)
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            pet = float(gap[i, j])
            if pet > max_pet:
                continue
            a, b = max(0, j - 5), min(len(vb) - 1, j + 5)
            if moved(vb[a:b + 1]) < 0.1 * w[j]:              # parked or waiting
                continue
            out.append(dict(pedestrian=p["id"], vehicle=v["id"], vehicle_kind=v["kind"], pet=round(pet, 2),
                            time=round(float(max(pt_[i], vt[j])), 2), x=float(foot[i, 0]), y=float(foot[i, 1]),
                            first="pedestrian" if pt_[i] < vt[j] else "vehicle",
                            # both on one spot at once means one hides the other: a person must look
                            uncertain=pet < 0.15))
    return sorted(out, key=lambda e: e["pet"])


def near_misses(found, limit=NEAR_MISS):
    return [e for e in found if e["pet"] < limit and not e["uncertain"]]
