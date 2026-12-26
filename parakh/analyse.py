"""Analyse one junction video: count near-misses, save clips for review and an annotated video.

    python -m parakh.analyse videos/cuttack.webm --region 0,300,1080,606 --tiles 3 --step 3 --name cuttack
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .conflicts import MAX_BLOCKED, blocked_view, encounters, is_walking, near_misses, walking_times
from .speed import passes
from .video import track_video

COLOURS = {"pedestrian": (0, 166, 242), "two-wheeler": (226, 76, 106), "vehicle": (224, 125, 37)}   # BGR
RED = (59, 59, 208)


def draw(img, tracks, events, t, blur=True):
    live = [(tr, [int(np.interp(t, tr["t"], tr["boxes"][:, i])) for i in range(4)])
            for tr in tracks if tr["t"][0] <= t <= tr["t"][-1]]
    if blur:                                                    # faces and number plates
        for tr, (x1, y1, x2, y2) in live:
            h, w = max(y2 - y1, 1), max(x2 - x1, 1)
            ys = (y1, y1 + int(0.3 * h)) if tr["kind"] != "vehicle" else (y1 + int(0.55 * h), y2)
            part = img[max(ys[0], 0):max(ys[1], 0), max(x1, 0):max(x2, 0)]
            if part.size:
                k = max(3, w // 4) | 1
                part[:] = cv2.blur(part, (k, k))
    for tr, (x1, y1, x2, y2) in live:
        c = COLOURS[tr["kind"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 1, cv2.LINE_AA)
        past = tr["t"] <= t
        foot = np.c_[(tr["boxes"][past, 0] + tr["boxes"][past, 2]) / 2, tr["boxes"][past, 3]][-15:]
        cv2.polylines(img, [foot.astype(np.int32)], False, c, 1, cv2.LINE_AA)
    for e in events:
        if e["time"] - 0.3 <= t <= e["time"] + 1.5:
            p = (int(e["x"]), int(e["y"]))
            cv2.circle(img, p, 22, RED, 2, cv2.LINE_AA)
            cv2.putText(img, f"{e['pet']:.1f}s gap", (p[0] + 26, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
    return img


def frame_at(video, t):
    v = cv2.VideoCapture(str(video))
    fps, img = v.get(cv2.CAP_PROP_FPS), None
    for _ in range(int(t * fps) + 1):                            # some web videos cannot seek reliably
        if not v.grab():
            break
        img = True
    return v.retrieve()[1] if img else None


def main(argv=None, progress=None):
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--name", required=True)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--end", type=int)
    a.add_argument("--step", type=int, default=2)
    a.add_argument("--tiles", type=int, default=2)
    a.add_argument("--region", help="x1,y1,x2,y2 of the road")
    a.add_argument("--block", type=float, default=30, help="seconds per time block")
    a.add_argument("--max-review", type=int, default=12)
    a.add_argument("--gate", help="two lines across the road, to measure speed: x1,y1,x2,y2,x3,y3,x4,y4")
    a.add_argument("--gate-metres", type=float, help="measured distance between the two lines")
    o = a.parse_args(argv)
    if bool(o.gate) != bool(o.gate_metres):
        a.error("--gate and --gate-metres go together")
    gate = np.array(list(map(float, o.gate.split(",")))).reshape(2, 2, 2) if o.gate else None
    region = tuple(map(int, o.region.split(","))) if o.region else None
    out = Path("results") / o.name
    out.mkdir(parents=True, exist_ok=True)

    run = track_video(o.video, o.start, o.end, o.step, o.tiles, region, cache=f"results/cache/{o.name}.pkl", progress=progress)
    tracks, t0 = run["tracks"], o.start / run["fps"]
    found = encounters(tracks)
    blocked = blocked_view(tracks)
    usable = blocked <= MAX_BLOCKED
    near = near_misses(found) if usable else []
    walkers = [tr for tr in tracks if tr["kind"] == "pedestrian" and is_walking(tr)]

    if not usable:
        print(f"CAMERA REFUSED: vehicles hide people {blocked:.0%} of the time (limit {MAX_BLOCKED:.0%}). "
              "Near-misses are not reported. Mount the camera higher or look straight down the crossing.")
    # Exposure is time spent moving on foot. A person hidden for a moment may become two tracks, which would
    # double a head count but barely changes the time.
    moving = np.concatenate([walking_times(p) for p in walkers] or [np.empty(0)])      # half-second steps
    n_blocks = max(1, int(run["seconds"] // o.block))
    with open(out / "blocks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "events", "exposure"])
        for b in range(n_blocks):
            lo, hi = t0 + b * o.block, t0 + (b + 1) * o.block
            w.writerow([b + 1, "" if not usable else sum(lo <= e["time"] < hi for e in near), round(((moving >= lo) & (moving < hi)).sum() / 120, 2)])
    counts = {k: sum(tr["kind"] == k for tr in tracks) for k in COLOURS}
    summary = dict(usable=usable, blocked=round(blocked, 3), seconds=round(run["seconds"], 1), tracks=counts, walking_minutes=round(len(moving) / 120, 1), near_misses=len(near) if usable else None,
                   near_miss_flags_before_check=len(near_misses(found)),
                   processing_seconds=round(run["took"]))
    if gate is not None:
        speeds = passes(tracks, gate, o.gate_metres)
        with open(out / "speeds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["time", "vehicle", "kind", "speed"])
            w.writeheader()
            w.writerows(speeds)
        summary.update(vehicles_timed=len(speeds),
                       median_kmh=round(float(np.median([s["speed"] for s in speeds])), 1) if speeds else None)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "near_misses.json").write_text(json.dumps(near, indent=2))
    print(json.dumps(summary, indent=2))

    v = cv2.VideoCapture(o.video)
    size = int(v.get(3)) // 2 * 2, int(v.get(4)) // 2 * 2
    vw = imageio_ffmpeg.write_frames(str(out / "annotated.mp4"), size, fps=run["fps"], pix_fmt_in="bgr24",
                                     macro_block_size=2, output_params=["-crf", "27"])
    vw.send(None)
    todo = {round(e["time"] * run["fps"]): i for i, e in enumerate(near[:o.max_review])}
    i, last = 0, o.end or v.get(cv2.CAP_PROP_FRAME_COUNT)
    while v.grab() and (o.end is None or i <= o.end):
        if i >= o.start:
            img = draw(v.retrieve()[1][:size[1], :size[0]].copy(), tracks, near, i / run["fps"])
            for line in gate if gate is not None else ():
                cv2.line(img, *(tuple(map(int, p)) for p in line), (255, 255, 255), 2, cv2.LINE_AA)
            vw.send(img.tobytes())
            if progress:
                progress("Saving the marked video", (i - o.start) / max(last - o.start, 1))
            if i in todo:
                cv2.imwrite(str(out / f"review_{todo[i] + 1:02d}.jpg"), img)
        i += 1
    vw.close()


if __name__ == "__main__":
    main()
