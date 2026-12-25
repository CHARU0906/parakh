"""Road-user detection with YOLOX-s (Apache-2.0, pretrained on COCO) through ONNX Runtime."""
import os

import cv2
import numpy as np
import onnxruntime as ort

NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TWO_WHEELERS = ("bicycle", "motorcycle")
SIZE = 640


class Detector:
    def __init__(self, path="models/yolox_s.onnx", min_score=0.1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 2)
        self.net = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.min_score = min_score
        grids, strides = [], []
        for s in (8, 16, 32):
            n = SIZE // s
            y, x = np.mgrid[:n, :n]
            grids.append(np.stack([x, y], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def _run(self, img):
        k = min(SIZE / img.shape[0], SIZE / img.shape[1])
        small = cv2.resize(img, None, fx=k, fy=k)
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        pad[:small.shape[0], :small.shape[1]] = small[:SIZE, :SIZE]
        out = self.net.run(None, {self.net.get_inputs()[0].name: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        xy, wh = (out[:, :2] + self.grid) * self.stride, np.exp(out[:, 2:4]) * self.stride
        cls = out[:, 5:][:, list(NAMES)] * out[:, 4:5]
        best = cls.argmax(1)
        return np.c_[(xy - wh / 2) / k, (xy + wh / 2) / k], cls.max(1), best

    def __call__(self, img, tiles=1):
        """Returns [x1, y1, x2, y2, score, class index into NAMES]. More tiles = smaller objects found, slower."""
        h, w = img.shape[:2]
        parts = [self._run(img)]
        if tiles > 1:
            tw = int(w / tiles * 1.25)
            for x0 in np.linspace(0, w - tw, tiles).astype(int):
                b, s, c = self._run(img[:, x0:x0 + tw])
                parts.append((b + [x0, 0, x0, 0], s, c))
        b, s, c = (np.concatenate(p) for p in zip(*parts))
        keep = s > self.min_score
        b, s, c = b[keep], s[keep], c[keep]
        out = []
        for group in ([0], [1, 3], [2, 4, 5]):              # cars, buses and trucks compete with each other
            i = np.flatnonzero(np.isin(c, group))
            if len(i):
                k = cv2.dnn.NMSBoxes(np.c_[b[i, :2], b[i, 2:] - b[i, :2]].tolist(), s[i].tolist(), self.min_score, 0.5)
                out += [np.r_[b[j], s[j], c[j]] for j in i[np.array(k).flatten()]]
        return merge_riders(drop_inside_vehicles(np.array(out).reshape(-1, 6)))


def class_name(index):
    return list(NAMES.values())[int(index)]


def drop_inside_vehicles(dets):
    """Remove half-vehicles left where tiles meet, and passengers seen through windows."""
    big = [d for d in dets if class_name(d[5]) in ("car", "bus", "truck") and d[4] > 0.3]
    keep = []
    for d in dets:
        area, name = (d[2] - d[0]) * (d[3] - d[1]), class_name(d[5])
        inside = False
        for v in big:
            w, h = min(d[2], v[2]) - max(d[0], v[0]), min(d[3], v[3]) - max(d[1], v[1])
            if w <= 0 or h <= 0 or w * h < 0.85 * area:
                continue
            if name == "person":
                inside |= d[3] < v[3] - 0.08 * (v[3] - v[1])     # feet above the wheels
            elif name not in TWO_WHEELERS:
                inside |= (v[2] - v[0]) * (v[3] - v[1]) > 1.3 * area
        if not inside:
            keep.append(d)
    return np.array(keep).reshape(-1, 6)


def merge_riders(dets):
    """A person sitting on a two-wheeler is part of it, not a pedestrian."""
    bikes = [d for d in dets if class_name(d[5]) in TWO_WHEELERS and d[4] > 0.25]
    keep = []
    for d in dets:
        if class_name(d[5]) == "person":
            foot_x, foot_y, h = (d[0] + d[2]) / 2, d[3], d[3] - d[1]
            if any(b[0] <= foot_x <= b[2] and b[1] <= foot_y <= b[3] + 0.1 * h and d[1] < b[1] for b in bikes):
                continue
        keep.append(d)
    return np.array(keep).reshape(-1, 6)
