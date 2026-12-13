"""Vision: video sampling, face detection (RetinaFace / YuNet), alignment, quality gate,
SFace embeddings and the ByteTrack tracker.

Detectors and embedders are plain functions chosen by name from DETECTORS / EMBEDDERS.
Adding a model = one new factory function + one dict entry + a config.yaml profile line.
"""
from __future__ import annotations

import logging
import math
import queue
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .core import Cfg, make_session, model_path

log = logging.getLogger("optimark.vision")

# ArcFace/SFace canonical 5-point template for a 112x112 crop:
# [left eye, right eye, nose, left mouth, right mouth] ("left" = left side of the image)
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


@dataclass
class Face:
    box: np.ndarray                    # x1, y1, x2, y2 in frame pixels
    score: float
    lmk: np.ndarray                    # (5, 2) in frame pixels
    quality: float = 0.0               # 0..1, filled by assess_quality
    good: bool = False                 # passed the quality gate
    reject: str = ""                   # reason when not good
    crop: np.ndarray | None = field(default=None, repr=False)   # aligned 112x112 BGR
    emb: np.ndarray | None = field(default=None, repr=False)    # L2-normalised embedding


# ============================================================================ video
def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info = dict(fps=fps, frames=n, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), duration=n / fps if n else 0.0)
    cap.release()
    return info


def iter_frames(path: str | Path, sample_fps: float) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, time_seconds, BGR frame) at ~sample_fps. Decoding runs in a background thread."""
    q: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()

    def producer() -> None:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise IOError(f"cannot open video: {path}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            stride = max(fps / sample_fps, 1.0)
            idx, nxt = 0, 0.0
            while not stop.is_set():
                if not cap.grab():
                    break
                if idx >= nxt:
                    ok, frame = cap.retrieve()
                    if ok:
                        q.put((idx, idx / fps, frame))
                    nxt += stride
                idx += 1
        except Exception as e:  # surfaced in the consumer
            q.put(e)
        finally:
            cap.release()
            q.put(None)

    t = threading.Thread(target=producer, daemon=True)
    t.start()
    try:
        while (item := q.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        while not q.empty():  # unblock producer
            try:
                q.get_nowait()
            except queue.Empty:
                break


# ============================================================================ detection
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression. boxes: (n,4) xyxy. Returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clip(0) * (iy2 - iy1).clip(0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _resize_long(img: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if abs(s - 1) < 0.02:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), s


@lru_cache(maxsize=16)
def _priors(H: int, W: int) -> np.ndarray:
    """RetinaFace anchors (cx, cy, w, h) normalised to the padded input, in the network's output order."""
    out = []
    for step, mins in zip((8, 16, 32), ((16, 32), (64, 128), (256, 512))):
        fh, fw = H // step, W // step
        ys, xs = np.mgrid[0:fh, 0:fw]
        cx, cy = (xs + 0.5) * step / W, (ys + 0.5) * step / H
        per = [np.stack([cx, cy, np.full_like(cx, m / W, dtype=np.float64), np.full_like(cy, m / H, dtype=np.float64)], -1)
               for m in mins]
        out.append(np.stack(per, 2).reshape(-1, 4))  # (fh, fw, anchors, 4) -> (n, 4)
    return np.concatenate(out).astype(np.float32)


def _make_retinaface(cfg: Cfg) -> Callable[[np.ndarray], list[Face]]:
    sess = make_session(cfg, "retinaface")
    mean = np.array([104, 117, 123], dtype=np.float32)
    thr = cfg.detect.score_min

    def run(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        H, W = math.ceil(h / 32) * 32, math.ceil(w / 32) * 32  # pad so feature maps are exact
        blob = np.zeros((1, 3, H, W), np.float32)
        blob[0, :, :h, :w] = (img.astype(np.float32) - mean).transpose(2, 0, 1)
        loc, conf, ldm = (o[0] for o in sess.run(None, {"input": blob}))
        pri = _priors(H, W)
        if len(pri) != len(loc):
            raise RuntimeError(f"anchor mismatch: {len(pri)} priors vs {len(loc)} predictions")
        keep = conf[:, 1] > thr
        loc, conf, ldm, pri = loc[keep], conf[keep, 1], ldm[keep], pri[keep]
        c = pri[:, :2] + loc[:, :2] * 0.1 * pri[:, 2:]
        wh = pri[:, 2:] * np.exp(loc[:, 2:] * 0.2)
        scale = np.array([W, H], np.float32)
        boxes = np.concatenate([(c - wh / 2) * scale, (c + wh / 2) * scale], 1)
        lm = (pri[:, None, :2] + ldm.reshape(-1, 5, 2) * 0.1 * pri[:, None, 2:]) * scale
        return boxes, conf, lm

    def detect(frame: np.ndarray, tile: bool, long_side: int | None = None) -> list[Face]:
        return _detect_with_tiles(frame, run, cfg, tile, long_side)

    return detect


def _make_yunet(cfg: Cfg) -> Callable[[np.ndarray], list[Face]]:
    det = cv2.FaceDetectorYN.create(str(model_path(cfg, "yunet")), "", (320, 320),
                                    cfg.detect.score_min, cfg.detect.nms_iou, 5000)

    def run(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        det.setInputSize((img.shape[1], img.shape[0]))
        _, res = det.detect(img)
        if res is None:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        boxes = np.concatenate([res[:, :2], res[:, :2] + res[:, 2:4]], 1)
        lm = res[:, 4:14].reshape(-1, 5, 2)   # right-eye, left-eye, nose, right-mouth, left-mouth (image-left first)
        return boxes, res[:, 14], lm

    def detect(frame: np.ndarray, tile: bool, long_side: int | None = None) -> list[Face]:
        return _detect_with_tiles(frame, run, cfg, tile, long_side)

    return detect


def _detect_with_tiles(frame: np.ndarray, run: Callable, cfg: Cfg, tile: bool, long_side: int | None = None) -> list[Face]:
    """Detect on the whole frame (resized to det_long_side) and, optionally, on overlapping tiles.
    Tiles keep small far-away faces at full resolution. Results are merged with NMS."""
    H, W = frame.shape[:2]
    long_side = long_side or cfg.prof.det_long_side
    all_b, all_s, all_l = [], [], []

    def add(img: np.ndarray, ox: float, oy: float) -> None:
        small, s = _resize_long(img, long_side)
        b, sc, lm = run(small)
        if len(b):
            b, lm = b / s, lm / s
            off = np.array([ox, oy, ox, oy], np.float32)
            all_b.append(b + off); all_s.append(sc); all_l.append(lm + off[:2])

    add(frame, 0, 0)
    if tile:
        g, ov = cfg.detect.tile_grid, cfg.detect.tile_overlap
        tw, th = W / (g - (g - 1) * ov), H / (g - (g - 1) * ov)
        for i in range(g):
            for j in range(g):
                x0, y0 = int(j * tw * (1 - ov)), int(i * th * (1 - ov))
                add(frame[y0:min(H, int(y0 + th)), x0:min(W, int(x0 + tw))], x0, y0)
    if not all_b:
        return []
    boxes, scores, lmks = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_l)
    keep = nms(boxes, scores, cfg.detect.nms_iou)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H - 1)
    return [Face(boxes[i], float(scores[i]), lmks[i]) for i in keep]


DETECTORS: dict[str, Callable[[Cfg], Callable]] = {"retinaface": _make_retinaface, "yunet": _make_yunet}


def load_detector(cfg: Cfg) -> Callable[[np.ndarray], list[Face]]:
    """Returns detect(frame) -> list[Face]. Tiling follows cfg.prof.tile (auto/on/off)."""
    inner = DETECTORS[cfg.prof.detector](cfg)
    mode = str(cfg.prof.tile).lower()

    def detect(frame: np.ndarray, long_side: int | None = None) -> list[Face]:
        """long_side overrides the profile's detection resolution (used for portrait enrollment photos, where the
        face is already huge: RetinaFace anchors top out near 512 px, so upscaling would split the face into fragments)."""
        use_tiles = mode in ("on", "true") or (mode == "auto" and max(frame.shape[:2]) > cfg.detect.tile_min_side)
        return inner(frame, use_tiles and long_side is None, long_side)

    return detect


# ============================================================================ alignment + quality
def align(frame: np.ndarray, lmk: np.ndarray) -> np.ndarray:
    """Warp the face to the canonical 112x112 ArcFace layout (similarity transform from 5 landmarks)."""
    M, _ = cv2.estimateAffinePartial2D(lmk.astype(np.float32), TEMPLATE, method=cv2.LMEDS)
    if M is None:
        raise ValueError("alignment failed")
    return cv2.warpAffine(frame, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def pose_from_landmarks(lmk: np.ndarray, pitch_ref: float = 0.60) -> tuple[float, float]:
    """Heuristic (yaw, pitch) in degrees from the 5 points. Good enough to gate extreme profile / up-down faces.
    pitch_ref = (nose-eyes)/(mouth-eyes) height ratio of a frontal face as the detector draws it (measured ~0.6 for
    RetinaFace on ChokePoint; the ArcFace template itself is 0.49). Only extremes are rejected, so this is not critical."""
    le, re, nose, lm, rm = lmk
    eye_mid, mouth_mid = (le + re) / 2, (lm + rm) / 2
    eye_d = max(float(np.linalg.norm(re - le)), 1e-6)
    yaw = math.degrees(math.asin(float(np.clip((nose[0] - eye_mid[0]) / (0.6 * eye_d), -1, 1))))
    frac = (nose[1] - eye_mid[1]) / max(float(mouth_mid[1] - eye_mid[1]), 1e-6)
    pitch = math.degrees(math.asin(float(np.clip((frac - pitch_ref) / 0.35, -1, 1))))
    return yaw, pitch


def assess_quality(face: Face, crop: np.ndarray, cfg: Cfg) -> None:
    """Fill face.quality / face.good / face.reject. Bad crops cause most wrong identifications."""
    q = cfg.quality
    eye_d = float(np.linalg.norm(face.lmk[1] - face.lmk[0]))
    blur = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    yaw, pitch = pose_from_landmarks(face.lmk, q.pitch_ref)
    reason = ""
    if eye_d < q.min_eye_dist_px:
        reason = f"small_face(eye_dist={eye_d:.0f}px)"
    elif face.score < q.min_det_score:
        reason = f"low_det_score({face.score:.2f})"
    elif blur < q.min_blur_var:
        reason = f"blurry(var={blur:.0f})"
    elif abs(yaw) > q.max_yaw_deg or abs(pitch) > q.max_pitch_deg:
        reason = f"pose(yaw={yaw:.0f},pitch={pitch:.0f})"
    size_f = min(1.0, eye_d / 60.0)
    sharp_f = min(1.0, blur / 150.0)
    pose_f = 1.0 - max(abs(yaw), abs(pitch)) / 90.0
    face.quality = float(np.clip(face.score * size_f * sharp_f * pose_f, 0, 1))
    face.good, face.reject = reason == "", reason
    face.crop = crop


def prepare_faces(frame: np.ndarray, faces: list[Face], cfg: Cfg) -> None:
    """Align + quality-assess every face in place."""
    for f in faces:
        try:
            assess_quality(f, align(frame, f.lmk), cfg)
        except Exception as e:
            f.good, f.reject = False, f"align_error({e})"


# ============================================================================ embedding
def _make_sface(cfg: Cfg) -> Callable[[list[np.ndarray]], np.ndarray]:
    sess = make_session(cfg, "sface")
    inp = sess.get_inputs()[0]
    fixed_batch = isinstance(inp.shape[0], int) and inp.shape[0] == 1

    def embed(crops: list[np.ndarray]) -> np.ndarray:
        """Aligned 112x112 BGR crops -> (n,128) L2-normalised. Flip test-time augmentation is applied:
        emb = normalise(f(x) + f(flip(x)))."""
        if not crops:
            return np.zeros((0, 128), np.float32)
        both = [c for x in crops for c in (x, cv2.flip(x, 1))]
        blob = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in both]).astype(np.float32).transpose(0, 3, 1, 2)
        if fixed_batch:
            raw = np.concatenate([sess.run(None, {inp.name: blob[i:i + 1]})[0] for i in range(len(blob))])
        else:
            raw = sess.run(None, {inp.name: blob})[0]
        raw = raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-9)
        e = raw[0::2] + raw[1::2]
        return (e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)).astype(np.float32)

    return embed


EMBEDDERS: dict[str, Callable[[Cfg], Callable]] = {"sface": _make_sface}


def load_embedder(cfg: Cfg) -> Callable[[list[np.ndarray]], np.ndarray]:
    return EMBEDDERS[cfg.prof.embedder](cfg)


# ============================================================================ tracker (ByteTrack)
class _Kalman:
    """Constant-velocity Kalman filter on (cx, cy, w, h, vx, vy, vw, vh)."""
    F = np.eye(8); F[:4, 4:] = np.eye(4)
    H = np.eye(4, 8)

    def __init__(self, box: np.ndarray):
        cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], float)
        self.P = np.diag([w / 10, h / 10, w / 10, h / 10, w, h, w, h]).astype(float) ** 2 / 100 + np.eye(8)
        self.P[4:, 4:] *= 10

    def predict(self) -> None:
        w, h = self.x[2], self.x[3]
        Q = np.diag([w / 20, h / 20, w / 20, h / 20, w / 40, h / 40, w / 40, h / 40]) ** 2
        self.x, self.P = self.F @ self.x, self.F @ self.P @ self.F.T + Q

    def update(self, box: np.ndarray) -> None:
        z = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]], float)
        R = np.diag([z[2] / 10, z[3] / 10, z[2] / 10, z[3] / 10]) ** 2
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


@dataclass
class _Track:
    id: int
    kf: _Kalman
    hits: int = 1
    missed: int = 0


class Tracker:
    """ByteTrack: two-stage IoU association (confident detections first, then weak ones rescue unmatched tracks).
    update() returns [(track_id, face)] for tracks matched this frame and confirmed (min_hits)."""

    def __init__(self, cfg: Cfg):
        self.c = cfg.track
        self.tracks: list[_Track] = []
        self._next = 1

    def _assign(self, trks: list[_Track], dets: list[Face], thr: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not trks or not dets:
            return [], list(range(len(trks))), list(range(len(dets)))
        cost = 1 - iou_matrix(np.stack([t.kf.box for t in trks]), np.stack([d.box for d in dets]))
        r, c = linear_sum_assignment(cost)
        pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] <= 1 - thr]
        mi, mj = {i for i, _ in pairs}, {j for _, j in pairs}
        return pairs, [i for i in range(len(trks)) if i not in mi], [j for j in range(len(dets)) if j not in mj]

    def update(self, faces: list[Face]) -> list[tuple[int, Face]]:
        for t in self.tracks:
            t.kf.predict()
        high = [f for f in faces if f.score >= self.c.high_score]
        low = [f for f in faces if self.c.low_score <= f.score < self.c.high_score]
        out: list[tuple[int, Face]] = []

        pairs, un_t, un_h = self._assign(self.tracks, high, self.c.match_iou)
        for ti, di in pairs:
            t = self.tracks[ti]; t.kf.update(high[di].box); t.hits += 1; t.missed = 0
            out.append((t.id, high[di]))
        rem = [self.tracks[i] for i in un_t]
        pairs2, still, _ = self._assign(rem, low, self.c.match_iou_low)
        for ti, di in pairs2:
            t = rem[ti]; t.kf.update(low[di].box); t.hits += 1; t.missed = 0
            out.append((t.id, low[di]))
        for i in still:
            rem[i].missed += 1
        for j in un_h:  # unmatched confident detections start new tracks
            t = _Track(self._next, _Kalman(high[j].box)); self._next += 1
            self.tracks.append(t)
            out.append((t.id, high[j]))
        self.tracks = [t for t in self.tracks if t.missed <= self.c.max_age_frames]
        return out
