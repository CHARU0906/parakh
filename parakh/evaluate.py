"""Measure accuracy against hand-labelled junction videos (Urban Tracker, Jodoin et al. 2014).

    python -m parakh.evaluate            (run python -m parakh.download first)
"""
import json
import sqlite3
from pathlib import Path

import numpy as np

from .conflicts import encounters, near_misses
from .track import iou
from .video import track_video

CLIPS = {"stmarc": (1000, 1999), "rouen": (20, 620), "sherbrooke": (2754, 3754)}
GT_KIND = {"cars": "vehicle", "pedestrians": "pedestrian", "bike": "two-wheeler"}   # one label file per type


def ground_truth(name, fps):
    out = []
    for suffix, kind in GT_KIND.items():
        path = Path(f"videos/{name}_gt_{suffix}.sqlite")
        if not path.exists():
            continue
        rows = {}
        for o, f, *b in sqlite3.connect(path).execute("select * from bounding_boxes order by object_id, frame_number"):
            rows.setdefault(o, []).append((f / fps, b))
        out += [dict(id=f"{suffix}{o}", kind=kind, t=np.array([r[0] for r in v]), boxes=np.array([r[1] for r in v]))
                for o, v in rows.items()]
    return out


def at(tracks, t, tol):
    out = []
    for tr in tracks:
        if tr["t"][0] - tol <= t <= tr["t"][-1] + tol:
            out.append((tr, [np.interp(t, tr["t"], tr["boxes"][:, i]) for i in range(4)]))
    return out


def users_found(gt, pred, fps):
    """How many labelled people and vehicles were followed for at least half their time in view?"""
    res = {}
    for g in gt:
        hits, best = 0, {}
        for t, b in zip(g["t"][::5], g["boxes"][::5]):
            near = at(pred, t, 0.5 / fps)
            if near:
                s = iou(np.array([b]), np.array([x[1] for x in near]))[0]
                if s.max() >= 0.3:
                    hits += 1
                    k = near[int(s.argmax())][0]
                    best[k["kind"]] = best.get(k["kind"], 0) + 1
        ok = hits / len(g["t"][::5]) >= 0.5
        r = res.setdefault(g["kind"], [0, 0, 0])
        r[0] += 1
        r[1] += ok
        r[2] += ok and max(best, key=best.get) == g["kind"]
    return {k: dict(labelled=v[0], followed=v[1], right_type=v[2]) for k, v in res.items()}


def match_events(truth, found, tol=1.0, dist=60):
    left, hits, err = list(found), 0, []
    for e in truth:
        c = [f for f in left if abs(f["time"] - e["time"]) < tol and np.hypot(f["x"] - e["x"], f["y"] - e["y"]) < dist]
        if c:
            b = min(c, key=lambda f: abs(f["pet"] - e["pet"]))
            left.remove(b)
            hits += 1
            err.append(abs(b["pet"] - e["pet"]))
    return hits, err


def main():
    res = {}
    for name, (a, b) in CLIPS.items():
        run = track_video(f"videos/{name}_video.avi", a, b, cache=f"results/cache/{name}.pkl")
        gt = ground_truth(name, run["fps"])
        truth = [e for e in encounters(gt) if not e["uncertain"]]
        found = [e for e in encounters(run["tracks"]) if not e["uncertain"]]
        hits, err = match_events(truth, found)
        near_hits, _ = match_events(near_misses(truth), near_misses(found))
        res[name] = dict(users=users_found(gt, run["tracks"], run["fps"]), true_encounters=len(truth),
                         found_encounters=len(found), matched=hits,
                         true_near=len(near_misses(truth)), found_near=len(near_misses(found)), matched_near=near_hits, pet_error=[round(x, 2) for x in err],
                         speed_x_realtime=round(run["seconds"] / run["took"], 2))
        print(name, json.dumps(res[name]))
    Path("results/accuracy.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
