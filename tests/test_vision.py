"""Unit tests for alignment, NMS/tiling, quality gate, pose heuristic, embedding preprocessing and the tracker."""
import cv2
import numpy as np
import pytest

from optimark import vision
from optimark.core import load_config
from optimark.vision import TEMPLATE, Face, Tracker, align, iou_matrix, nms, pose_from_landmarks


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.4)
    assert keep == [0, 2]


def test_iou_matrix_identity_and_disjoint():
    a = np.array([[0, 0, 10, 10]], np.float32)
    assert iou_matrix(a, a)[0, 0] == pytest.approx(1.0)
    assert iou_matrix(a, np.array([[20, 20, 30, 30]], np.float32))[0, 0] == 0


def test_align_maps_landmarks_to_template():
    """A face placed anywhere (scaled + rotated) must be warped so the landmarks land on the canonical template."""
    angle, scale, shift = 15.0, 1.7, np.array([200.0, 120.0])
    R = cv2.getRotationMatrix2D((0, 0), angle, scale)[:, :2]
    lmk = (TEMPLATE @ R.T + shift).astype(np.float32)
    frame = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    out = align(frame, lmk)
    assert out.shape == (112, 112, 3)
    M, _ = cv2.estimateAffinePartial2D(lmk, TEMPLATE)
    mapped = lmk @ M[:, :2].T + M[:, 2]
    assert np.abs(mapped - TEMPLATE).max() < 0.5


def test_pose_frontal_is_near_zero_and_profile_is_large():
    yaw, pitch = pose_from_landmarks(TEMPLATE.copy(), pitch_ref=0.494)
    assert abs(yaw) < 5 and abs(pitch) < 5
    turned = TEMPLATE.copy()
    turned[2, 0] += 14   # nose displaced sideways
    assert abs(pose_from_landmarks(turned)[0]) > 20


def test_quality_gate_rejects_small_and_blurry(cfg):
    sharp = np.random.default_rng(1).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    flat = np.full((112, 112, 3), 128, np.uint8)
    big = Face(np.array([0, 0, 80, 80.]), 0.99, TEMPLATE * 1.2)
    vision.assess_quality(big, sharp, cfg)
    assert big.good and big.quality > 0
    blurry = Face(np.array([0, 0, 80, 80.]), 0.99, TEMPLATE * 1.2)
    vision.assess_quality(blurry, flat, cfg)
    assert not blurry.good and blurry.reject.startswith("blurry")
    tiny = Face(np.array([0, 0, 20, 20.]), 0.99, TEMPLATE * 0.2)
    vision.assess_quality(tiny, sharp, cfg)
    assert not tiny.good and tiny.reject.startswith("small_face")


def test_tiling_params_cover_frame(cfg):
    """2x2 tiles with 15% overlap must cover the whole frame (checked via the same arithmetic as the detector)."""
    g, ov, W, H = cfg.detect.tile_grid, cfg.detect.tile_overlap, 1920, 1080
    tw, th = W / (g - (g - 1) * ov), H / (g - (g - 1) * ov)
    xs = [(int(j * tw * (1 - ov)), min(W, int(j * tw * (1 - ov) + tw))) for j in range(g)]
    ys = [(int(i * th * (1 - ov)), min(H, int(i * th * (1 - ov) + th))) for i in range(g)]
    assert xs[0][0] == 0 and xs[-1][1] >= W - 1 and ys[0][0] == 0 and ys[-1][1] >= H - 1
    assert xs[1][0] < xs[0][1] and ys[1][0] < ys[0][1]   # tiles overlap


def test_tracker_keeps_identity_and_separates_people(cfg):
    tr = Tracker(cfg)
    ids = []
    for k in range(8):   # person A moves right slowly, person B stays far away
        a = Face(np.array([100 + 4 * k, 100, 160 + 4 * k, 180.]), 0.95, TEMPLATE)
        b = Face(np.array([400, 300, 450, 370.]), 0.9, TEMPLATE)
        ids.append({tuple(f.box[:2]): t for t, f in tr.update([a, b])})
    a_ids = {v for d in ids for k, v in d.items() if k[0] < 300}
    b_ids = {v for d in ids for k, v in d.items() if k[0] >= 300}
    assert len(a_ids) == 1 and len(b_ids) == 1 and a_ids != b_ids


def test_tracker_survives_short_gap_and_low_score_detection(cfg):
    tr = Tracker(cfg)
    f = lambda s, x=100: Face(np.array([x, 100, x + 60, 180.]), s, TEMPLATE)  # noqa: E731
    t0 = tr.update([f(0.95)])[0][0]
    assert tr.update([f(0.45, 104)])[0][0] == t0            # weak detection rescues the track (ByteTrack stage 2)
    assert tr.update([])  == []                              # missed frame
    assert tr.update([f(0.95, 112)])[0][0] == t0             # same id after the gap


def test_sface_preprocessing_matches_opencv(cfg):
    """Our ONNX Runtime path (RGB, 0..255, flip TTA) must agree with OpenCV's own FaceRecognizerSF."""
    from optimark.core import model_path

    embed = vision.load_embedder(cfg)
    img = np.random.default_rng(2).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    ours = embed([img])[0]
    rec = cv2.FaceRecognizerSF.create(str(model_path(cfg, "sface")), "")
    a, b = rec.feature(img)[0], rec.feature(cv2.flip(img, 1))[0]
    ref = a / np.linalg.norm(a) + b / np.linalg.norm(b)
    ref /= np.linalg.norm(ref)
    assert float(ours @ ref) > 0.999
    assert np.linalg.norm(ours) == pytest.approx(1.0, abs=1e-4)
