"""Video in, tracks and near-misses out."""
import pickle
import time
from pathlib import Path

import cv2

from .detect import Detector
from .track import Tracker


def track_video(path, start=0, end=None, step=2, tiles=2, region=None, detector=None, cache=None, progress=None):
    """Track every road user. Times are in seconds from the start of the video.

    region = (x1, y1, x2, y2) looks only at the road, which makes distant people larger to the detector.
    """
    file = Path(path).stat()
    key = (str(path), file.st_size, file.st_mtime, start, end, step, tiles, region)
    if cache and Path(cache).exists():
        saved = pickle.loads(Path(cache).read_bytes())
        if saved.get("key") == key:                          # same name but another video: analyse again
            return saved
    det, tr = detector or Detector(), Tracker()
    v = cv2.VideoCapture(str(path))
    fps, n, i, t0 = v.get(cv2.CAP_PROP_FPS), 0, 0, time.time()
    first, last = start, (v.get(cv2.CAP_PROP_FRAME_COUNT) if end is None else end)
    while True:
        if not v.grab() or (end is not None and i > end):
            break
        if i >= start and (i - start) % step == 0:
            img = v.retrieve()[1]
            x1, y1, x2, y2 = region or (0, 0, img.shape[1], img.shape[0])
            dets = det(img[y1:y2, x1:x2], tiles)
            dets[:, :4] += [x1, y1, x1, y1]
            tr.update(i / fps, dets)
            n += 1
            if progress:
                progress("Following road users", (i - first) / max(last - first, 1))
        i += 1
    out = dict(key=key, tracks=tr.result(), fps=fps, frames=n, seconds=n * step / fps, took=time.time() - t0)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_bytes(pickle.dumps(out))
    return out
