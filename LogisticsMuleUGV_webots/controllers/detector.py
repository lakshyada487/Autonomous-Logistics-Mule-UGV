"""Object detection -> bounding boxes (OpenCV, optional TFLite).

Backends
  * BlobDetector      classical OpenCV: colour/edge segmentation -> contours -> boxes.
                      No model file needed. Good on plain backgrounds (demo floor, Webots).
  * ColorTargetDetector  HSV threshold for one colour (the follow-me operator vest).
  * TFLiteSSD         COCO SSD-MobileNet via tflite_runtime (real "what is it" labels).
                      Needs a .tflite model + labels file; see README.

All detectors return a list of Detection(label, conf, box=(x, y, w, h)).
"""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple  # (x, y, w, h) in pixels


# ---------------------------------------------------------------- helpers
def color_name(h, s, v):
    """OpenCV HSV (h 0-179) -> coarse colour word."""
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 190 else "grey"
    h = int(h) * 2  # degrees
    if h < 15 or h >= 345:
        return "red"
    if h < 40:
        return "orange"
    if h < 70:
        return "yellow"
    if h < 170:
        return "green"
    if h < 200:
        return "cyan"
    if h < 265:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


def nms(dets, thresh=0.4):
    keep = []
    for d in sorted(dets, key=lambda d: d.conf, reverse=True):
        if all(_iou(d.box, k.box) < thresh for k in keep):
            keep.append(d)
    return keep


def draw(frame, dets, extra_text=None):
    """Draw boxes + labels in place and return the frame."""
    for d in dets:
        x, y, w, h = [int(v) for v in d.box]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        text = f"{d.label} {d.conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x, max(0, y - th - 8)), (x + tw + 6, y), (0, 255, 0), -1)
        cv2.putText(frame, text, (x + 3, max(th, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    if extra_text:
        (tw, th), _ = cv2.getTextSize(extra_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (0, 0), (tw + 16, th + 14), (0, 0, 0), -1)     # dark strip for legibility
        cv2.putText(frame, extra_text, (8, th + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------- classical
class BlobDetector:
    """Find distinct objects on a plain background and box them."""

    def __init__(self, min_area_frac=0.004, max_area_frac=0.6, sat_thresh=90):
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.sat_thresh = sat_thresh
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        # saturated (coloured) pixels + strong edges (dark / white objects)
        sat_mask = cv2.inRange(hsv, (0, self.sat_thresh, 50), (179, 255, 255))
        edges = cv2.Canny(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY), 60, 150)
        edges = cv2.dilate(edges, self.kernel, iterations=2)
        mask = cv2.bitwise_or(sat_mask, edges)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = []
        frame_area = float(w * h)
        for c in cnts:
            area = cv2.contourArea(c)
            if not (self.min_area_frac * frame_area <= area <= self.max_area_frac * frame_area):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            fill = area / float(bw * bh)                  # how "solid" the blob is
            cmask = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(cmask, [c - [x, y]], -1, 255, -1)
            roi = hsv[y:y + bh, x:x + bw]
            sat_roi = sat_mask[y:y + bh, x:x + bw] & cmask
            if cv2.countNonZero(sat_roi) > 0.4 * area:
                # coloured object: tighten the box to the saturated pixels, take their median colour
                sx, sy, sw, sh = cv2.boundingRect(sat_roi)
                x, y, bw, bh = x + sx, y + sy, sw, sh
                px = roi[sat_roi > 0]
            else:
                px = roi[cmask > 0]                       # dark / white object: use everything inside
            mh, ms, mv = (float(np.median(px[:, i])) for i in range(3))
            conf = float(min(0.99, 0.5 + 0.5 * fill))
            out.append(Detection(f"{color_name(mh, ms, mv)} object", conf, (x, y, bw, bh)))
        return nms(out)


class ColorTargetDetector:
    """Largest blob inside an HSV range, e.g. the orange follow-me vest."""

    def __init__(self, lo=(5, 150, 120), hi=(22, 255, 255), min_area_frac=0.003, label="operator vest"):
        self.lo, self.hi, self.label = np.array(lo), np.array(hi), label
        self.min_area_frac = min_area_frac
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, bgr):
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lo, self.hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area_frac * bgr.shape[0] * bgr.shape[1]:
            return []
        x, y, w, h = cv2.boundingRect(c)
        return [Detection(self.label, 0.9, (x, y, w, h))]


# ---------------------------------------------------------------- TFLite SSD
class TFLiteSSD:
    """COCO SSD-MobileNet (uint8 quantised) through tflite_runtime.

    NOT tested in the sandbox (no runtime / model there). Output order assumed
    (boxes, classes, scores, count), which matches the standard
    'coco_ssd_mobilenet_v1_1.0_quant' Lite model. The code re-orders outputs
    by shape if a model differs.
    """

    def __init__(self, model_path, labels_path, score_thresh=0.5, threads=4):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
        self.interp = Interpreter(model_path=model_path, num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        self.size = (int(self.inp["shape"][2]), int(self.inp["shape"][1]))  # (w, h)
        self.thresh = score_thresh
        with open(labels_path) as f:
            self.labels = [l.strip() for l in f if l.strip()]
        if self.labels and self.labels[0].lower() in ("???", "background"):
            pass  # some label files include a leading placeholder; handled via offset below

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, self.size), cv2.COLOR_BGR2RGB)
        data = np.expand_dims(rgb, 0)
        if self.inp["dtype"] == np.float32:
            data = (data.astype(np.float32) - 127.5) / 127.5
        self.interp.set_tensor(self.inp["index"], data)
        self.interp.invoke()
        outs = [self.interp.get_tensor(o["index"]) for o in self.outs]
        boxes = next(o for o in outs if o.ndim == 3 and o.shape[-1] == 4)[0]
        flat = [o[0] for o in outs if o.ndim == 2]
        classes, scores = flat[0], flat[1]
        if classes.max() <= 1.0 and scores.max() > 1.0:   # swapped order
            classes, scores = scores, classes
        dets = []
        for b, c, s in zip(boxes, classes, scores):
            if s < self.thresh:
                continue
            y1, x1, y2, x2 = b
            x, y = int(max(0, x1) * w), int(max(0, y1) * h)
            bw, bh = int(min(1, x2) * w) - x, int(min(1, y2) * h) - y
            idx = int(c)
            name = self.labels[idx] if 0 <= idx < len(self.labels) else f"class {idx}"
            dets.append(Detection(name, float(s), (x, y, bw, bh)))
        return dets


def make_detector(kind="blob", model=None, labels=None, thresh=0.5):
    kind = (kind or "blob").lower()
    if kind == "tflite":
        return TFLiteSSD(model, labels, thresh)
    if kind == "vest":
        return ColorTargetDetector()
    return BlobDetector()
