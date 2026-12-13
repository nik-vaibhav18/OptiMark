"""Dev-time asset tool (NOT shipped to the client): models and the ChokePoint test dataset.

Subcommands
  download-models     fetch YuNet + SFace (GitHub, OpenCV Zoo) and RetinaFace weights (Google Drive via gdown),
                      then write sha256 values into models/manifest.json
  export-retinaface   convert Resnet50_Final.pth -> retinaface_r50.onnx   (needs torch+torchvision+onnx;
                      run it in a throwaway env, torch is never a runtime dependency)
  prepare-chokepoint  download a subset of ChokePoint, build MP4 test videos, the gallery and people.csv

The RetinaFace network definition below is adapted from biubug6/Pytorch_Retinaface (MIT License,
Copyright (c) 2019, repository contributors). See THIRD_PARTY_LICENSES.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MANIFEST = MODELS / "manifest.json"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
RETINA_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1oZRSG0ZegbVkVwUd8wUIQx8W7yfZ_ki1"

MODEL_TABLE = {
    "yunet": dict(file="face_detection_yunet_2026may.onnx", license="MIT (OpenCV Zoo)",
                  url=f"{ZOO}/face_detection_yunet/face_detection_yunet_2026may.onnx"),
    "sface": dict(file="face_recognition_sface_2021dec.onnx", license="Apache-2.0 (OpenCV Zoo)",
                  url=f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
    "retinaface": dict(file="retinaface_r50.onnx", license="MIT (biubug6/Pytorch_Retinaface)",
                       url=RETINA_DRIVE_FOLDER + "  (exported to ONNX with `export-retinaface`)"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  GET {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def write_manifest() -> None:
    out = {}
    for k, e in MODEL_TABLE.items():
        p = MODELS / e["file"]
        out[k] = {**e, "sha256": sha256(p) if p.exists() else ""}
    MANIFEST.write_text(json.dumps({"models": out}, indent=2), encoding="utf-8")
    for k, e in out.items():
        print(f"  {k:11s} {e['file']:38s} {'sha256 ' + e['sha256'][:12] if e['sha256'] else 'MISSING'}")


# --------------------------------------------------------------------------------------- models
def cmd_download_models(a: argparse.Namespace) -> None:
    MODELS.mkdir(exist_ok=True)
    for k in ("yunet", "sface"):
        e = MODEL_TABLE[k]
        p = MODELS / e["file"]
        if not p.exists():
            fetch(e["url"], p)
        if p.read_bytes()[:20].startswith(b"version https://git-lfs"):
            sys.exit(f"{p.name} is a git-lfs pointer, not a model; use the media.githubusercontent URL")
    pth = MODELS / "Resnet50_Final.pth"
    if not pth.exists() and not (MODELS / MODEL_TABLE["retinaface"]["file"]).exists():
        import gdown  # dev-only dependency

        print("  fetching RetinaFace weights from Google Drive (may be rate limited; retry later if so)")
        tmp = MODELS / "_rf_download"
        gdown.download_folder(RETINA_DRIVE_FOLDER, output=str(tmp), quiet=True, use_cookies=False)
        found = list(tmp.rglob("Resnet50_Final.pth"))
        if not found:
            sys.exit("Resnet50_Final.pth not found in Drive folder. Download it manually from "
                     f"{RETINA_DRIVE_FOLDER} into models/")
        shutil.move(str(found[0]), pth)
        shutil.rmtree(tmp, ignore_errors=True)
    write_manifest()


def build_retinaface():
    """RetinaFace-ResNet50 (test phase). Attribute names match the original checkpoint keys."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as tvm
    import torchvision.models._utils as tvu

    def conv_bn(i, o, s=1, k=3, relu=True):
        pad = 1 if k == 3 else 0
        layers = [nn.Conv2d(i, o, k, s, pad, bias=False), nn.BatchNorm2d(o)]
        return nn.Sequential(*layers, nn.LeakyReLU(0.0, inplace=True)) if relu else nn.Sequential(*layers)

    class SSH(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.conv3X3 = conv_bn(i, o // 2, relu=False)
            self.conv5X5_1 = conv_bn(i, o // 4)
            self.conv5X5_2 = conv_bn(o // 4, o // 4, relu=False)
            self.conv7X7_2 = conv_bn(o // 4, o // 4)
            self.conv7x7_3 = conv_bn(o // 4, o // 4, relu=False)

        def forward(self, x):
            c5 = self.conv5X5_1(x)
            return F.relu(torch.cat([self.conv3X3(x), self.conv5X5_2(c5), self.conv7x7_3(self.conv7X7_2(c5))], 1))

    class FPN(nn.Module):
        def __init__(self, ins, o):
            super().__init__()
            self.output1, self.output2, self.output3 = (conv_bn(c, o, k=1) for c in ins)
            self.merge1, self.merge2 = conv_bn(o, o), conv_bn(o, o)

        def forward(self, d):
            x = list(d.values())
            o1, o2, o3 = self.output1(x[0]), self.output2(x[1]), self.output3(x[2])
            o2 = self.merge2(o2 + F.interpolate(o3, size=o2.shape[2:], mode="nearest"))
            o1 = self.merge1(o1 + F.interpolate(o2, size=o1.shape[2:], mode="nearest"))
            return [o1, o2, o3]

    class Head(nn.Module):
        def __init__(self, i, per):  # 2 anchors per location
            super().__init__()
            self.per = per
            self.conv1x1 = nn.Conv2d(i, 2 * per, 1)

        def forward(self, x):
            return self.conv1x1(x).permute(0, 2, 3, 1).contiguous().view(x.shape[0], -1, self.per)

    class RetinaFace(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = tvu.IntermediateLayerGetter(tvm.resnet50(weights=None),
                                                    {"layer2": 1, "layer3": 2, "layer4": 3})
            self.fpn = FPN([512, 1024, 2048], 256)
            self.ssh1, self.ssh2, self.ssh3 = SSH(256, 256), SSH(256, 256), SSH(256, 256)
            self.ClassHead = nn.ModuleList(Head(256, 2) for _ in range(3))
            self.BboxHead = nn.ModuleList(Head(256, 4) for _ in range(3))
            self.LandmarkHead = nn.ModuleList(Head(256, 10) for _ in range(3))

        def forward(self, x):
            f = self.fpn(self.body(x))
            f = [self.ssh1(f[0]), self.ssh2(f[1]), self.ssh3(f[2])]
            box = torch.cat([h(t) for h, t in zip(self.BboxHead, f)], 1)
            cls = torch.cat([h(t) for h, t in zip(self.ClassHead, f)], 1)
            ldm = torch.cat([h(t) for h, t in zip(self.LandmarkHead, f)], 1)
            return box, F.softmax(cls, -1), ldm

    return RetinaFace()


def cmd_export_retinaface(a: argparse.Namespace) -> None:
    import torch

    net = build_retinaface()
    sd = torch.load(a.pth, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        sys.exit(f"state_dict mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    net.eval()
    dummy = torch.randn(1, 3, 640, 640)
    torch.onnx.export(net, dummy, a.out, opset_version=13, input_names=["input"],
                      output_names=["loc", "conf", "landms"], dynamo=False,
                      dynamic_axes={"input": {2: "h", 3: "w"}, "loc": {1: "n"}, "conf": {1: "n"}, "landms": {1: "n"}})
    print(f"exported {a.out}")
    write_manifest()


# --------------------------------------------------------------------------------------- chokepoint
# ChokePoint (NICTA, Zenodo 815657): research-only licence. Used for internal evaluation + demo, never shipped.
CP = ROOT / "data" / "chokepoint"
ZENODO = "https://zenodo.org/records/815657/files"
# Gallery photos come from these sequences ONLY; they are never used as test videos (no leakage).
GALLERY_SEQS = [("P1E_S1", "C1", 3), ("P1E_S2", "C2", 2)]          # (sequence, camera, photos per subject)
# dev = calibrate thresholds, test = held-out report. Cameras follow the dataset README's "most frontal" list.
TEST_SEQS = [("P1E_S3", "C3", "dev"), ("P1E_S4", "C1", "dev"), ("P1L_S1", "C1", "test"), ("P2L_S1", "C1", "test")]


def safe_name(name: str) -> str:
    """Reject archive member names that could escape the destination folder."""
    base = Path(name).name
    if not base or base in (".", "..") or name.startswith(("/", "\\")) or ".." in Path(name).parts:
        raise ValueError(f"unsafe archive member: {name!r}")
    return base


def extract_camera(archive: Path, seq: str, cam: str, dest: Path) -> list[Path]:
    """Pull the JPEG frames of one camera out of a ChokePoint sequence archive (tar.xz of per-camera tar.xz).
    Only .jpg files are written, into `dest/<folder name inside the camera archive>/` (e.g. P2L_S1_C1.1 and
    P2L_S1_C1.2 are two separate recordings); every name is sanitised so nothing can escape `dest`."""
    import tarfile

    out: list[Path] = []
    with tarfile.open(archive, "r:xz") as outer:
        for m in outer:
            n = Path(m.name).name
            if not (m.isfile() and n.startswith(f"{seq}_{cam}") and n.endswith(".tar.xz")):
                continue
            with tarfile.open(fileobj=outer.extractfile(m), mode="r:xz") as inner:
                for im in inner:
                    if not (im.isfile() and im.name.lower().endswith(".jpg")):
                        continue
                    d = dest / safe_name(Path(im.name).parent.name or n[: -len(".tar.xz")])
                    d.mkdir(parents=True, exist_ok=True)
                    f = d / safe_name(im.name)
                    if not f.exists():
                        f.write_bytes(inner.extractfile(im).read())
                    if d not in out:
                        out.append(d)
    if not out:
        sys.exit(f"camera {cam} of {seq} not found in {archive.name}")
    return out


def frames_to_video(frames_dir: Path, out: Path, fps: float = 30.0) -> list[int]:
    """Frames -> MP4. Some sequences skip frame numbers, so the original numbers are returned (and saved next to the
    video as .frames.json) to map video frame index -> ground-truth frame number."""
    import cv2

    files = sorted(frames_dir.glob("*.jpg"))
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in files:
        vw.write(cv2.imread(str(f)))
    vw.release()
    nums = [int(f.stem) for f in files]
    out.with_suffix(".frames.json").write_text(json.dumps(nums), encoding="utf-8")
    return nums


def fetch_zenodo(name: str) -> Path:
    dest = CP / "raw" / name
    if not dest.exists():
        print(f"downloading {name} ...")
        fetch(f"{ZENODO}/{name}?download=1", dest)
    return dest


def pick_photos(subject: str, frames: list[tuple[Path, dict, int]], n: int) -> list:
    """Choose n sharp, level, large faces of one subject, spaced apart in time.
    frames: [(frames_dir, gt, quota_share)] -> list of (image crop)"""
    import math

    import cv2

    cands = []
    for fdir, gt, _ in frames:
        for fno, people in gt.items():
            for pid, le, re in people:
                if pid != subject:
                    continue
                e = math.dist(le, re)
                if e < 18 or abs(re[1] - le[1]) / e >= 0.25 or not (fdir / f"{fno:08d}.jpg").exists():
                    continue
                cx, cy = (le[0] + re[0]) / 2, (le[1] + re[1]) / 2
                # a gallery photo must show ONE person: skip frames where another annotated face is inside the crop
                if any(o != subject and abs((l[0] + r[0]) / 2 - cx) < 2.4 * e and abs((l[1] + r[1]) / 2 - cy) < 3.2 * e
                       for o, l, r in people):
                    continue
                cands.append((e, fdir, fno, le, re))
    cands.sort(key=lambda c: -c[0])
    scored = []
    for e, fdir, fno, le, re in cands[:80]:
        img = cv2.imread(str(fdir / f"{fno:08d}.jpg"))
        cx, cy = (le[0] + re[0]) / 2, (le[1] + re[1]) / 2
        x1, x2, y1, y2 = int(cx - 1.5 * e), int(cx + 1.5 * e), int(cy - 1.4 * e), int(cy + 2.3 * e)
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue
        sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        scored.append((e * min(1.0, sharp / 60.0), fdir, fno, crop))
    scored.sort(key=lambda c: -c[0])
    chosen = []
    for sc, fdir, fno, crop in scored:
        if all(not (c[1] == fdir and abs(c[2] - fno) < 25) for c in chosen):
            chosen.append((sc, fdir, fno, crop))
        if len(chosen) == n:
            break
    return [cv2.resize(c[3], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) for c in chosen]


def cmd_prepare_chokepoint(a: argparse.Namespace) -> None:
    import csv

    import cv2

    sys.path.insert(0, str(ROOT))
    from optimark.evaluate import MIN_GT_FRAMES, parse_gt, subjects_in

    gt_dir = CP / "gt_extract"
    if not (gt_dir / "groundtruth").exists():
        import tarfile

        with tarfile.open(fetch_zenodo("groundtruth.tar.xz"), "r:xz") as t:
            for m in t:
                if m.isfile() and m.name.endswith(".xml"):
                    (gt_dir / "groundtruth").mkdir(parents=True, exist_ok=True)
                    (gt_dir / "groundtruth" / safe_name(m.name)).write_bytes(t.extractfile(m).read())
    gtp = gt_dir / "groundtruth"

    # ---- 1. gallery photos from the gallery sequences only
    frames = []
    for seq, cam, share in GALLERY_SEQS:
        d = extract_camera(fetch_zenodo(f"{seq}.tar.xz"), seq, cam, CP / "frames")[0]
        frames.append((d, parse_gt(gtp / f"{d.name}.xml"), share))
    subjects = sorted(set.intersection(*[{p for fr in gt.values() for p, _, _ in fr} for _, gt, _ in frames]))
    photos_root = CP / "gallery_photos"
    with open(CP / "people.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["external_id", "name", "department", "email", "phone"])
        for sid in subjects:
            imgs = []
            for fdir, gt, share in frames:
                imgs += pick_photos(sid, [(fdir, gt, share)], share)
            if len(imgs) < 3:
                print(f"  subject {sid}: only {len(imgs)} usable photos, skipped")
                continue
            for i, im in enumerate(imgs):
                p = photos_root / sid / f"photo_{i + 1}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            w.writerow([sid, f"Subject {sid}", "ChokePoint Demo", "", ""])
        print(f"gallery photos -> {photos_root}  ({len(subjects)} subjects)")

    # ---- 2. test videos (+ ground-truth list for `optimark eval`)
    manifest = []
    for seq, cam, role in TEST_SEQS:
        for d in extract_camera(fetch_zenodo(f"{seq}.tar.xz"), seq, cam, CP / "frames"):
            gt_file = gtp / f"{d.name}.xml"
            if not gt_file.exists():
                print(f"  no ground truth for {d.name}, skipped")
                continue
            vid = CP / "videos" / f"{d.name}.mp4"
            if not vid.exists():
                frames_to_video(d, vid)
            n = len([s for s, (k, _) in subjects_in(parse_gt(gt_file)).items() if k >= MIN_GT_FRAMES])
            manifest.append(dict(name=d.name, video=str(vid), gt=[str(gt_file)], role=role,
                                 frames_map=str(vid.with_suffix(".frames.json"))))
            print(f"  video {vid.name}: {n} annotated subjects ({role})")
    (CP / "tests.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nnext:\n  optimark db init\n  optimark enroll bulk --csv {CP / 'people.csv'} --images-root {photos_root}\n"
          f"  optimark eval --manifest {CP / 'tests.json'}")
    if a.enroll:
        from optimark.core import load_config
        from optimark.db import init_db
        from optimark.pipeline import enroll_bulk

        cfg = load_config()
        init_db(cfg)
        print(enroll_bulk(cfg, CP / "people.csv", photos_root))


# --------------------------------------------------------------------------------------- classroom demo
# Mixkit "Stock Video Free" clips (https://mixkit.co/license/#videoFree): free to use, kept in data/ (git-ignored).
MIXKIT = "https://assets.mixkit.co/videos/{id}/{id}-720.mp4"


def cmd_classroom_demo(a: argparse.Namespace) -> None:
    """Multi-person classroom test without identity labels: people are discovered by tracking the FIRST part of the video,
    their best faces become the enrollment photos, `--holdout` of them are deliberately NOT enrolled (strangers), and the
    attendance run happens on the SECOND part. Uses its own database, so the ChokePoint demo DB is untouched."""
    import csv

    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from optimark import db, vision
    from optimark.core import load_config
    from optimark.pipeline import _evidence_crop, enroll_bulk, run_attendance, session_tables

    work = ROOT / "data" / "classroom" / f"demo_{a.clip}"
    video = ROOT / "data" / "classroom" / f"mixkit_{a.clip}.mp4"
    if not video.exists():
        fetch(MIXKIT.format(id=a.clip), video)
    cfg = load_config(profile=a.profile)
    cfg.db_url = "sqlite:///" + (work / "demo.db").as_posix()
    cfg.paths.data_dir, cfg.paths.reports_dir = str(work / "data"), str(work / "reports")
    if (work / "demo.db").exists():
        (work / "demo.db").unlink()
    shutil.rmtree(work / "photos", ignore_errors=True)
    db.get_engine.cache_clear()
    db.init_db(cfg)

    info = vision.video_info(video)
    split_t = info["duration"] * a.split
    detect = vision.load_detector(cfg)
    tracker = vision.Tracker(cfg)
    seen: dict[int, list] = {}      # track id -> [(quality, frame, face, t)]
    for _, t, frame in vision.iter_frames(video, cfg.video.sample_fps):
        if t >= split_t:
            break
        faces = detect(frame)
        vision.prepare_faces(frame, faces, cfg)
        for tid, f in tracker.update(faces):
            if f.good:
                seen.setdefault(tid, []).append((f.quality, frame.copy(), f, t))
    people = sorted((t for t, v in seen.items() if len(v) >= 6),
                    key=lambda t: np.mean([(v[2].box[0] + v[2].box[2]) / 2 for v in seen[t]]))
    print(f"{len(people)} people tracked in the first {split_t:.1f}s (left to right): tracks {people}")
    enrolled = people[: len(people) - a.holdout] if a.holdout else people
    held = people[len(people) - a.holdout:] if a.holdout else []

    rows = []
    for k, tid in enumerate(enrolled, 1):
        sid = f"S{k:02d}"
        best, picks = sorted(seen[tid], key=lambda v: -v[0]), []
        for q, frame, f, t in best:
            if all(abs(t - p[3]) > 0.4 for p in picks):
                picks.append((q, frame, f, t))
            if len(picks) == 4:
                break
        for i, (_, frame, f, _) in enumerate(picks):
            crop = _evidence_crop(frame, f.box, margin=0.15, min_side=360)
            out = work / "photos" / sid / f"{i}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop)
        rows.append([sid, f"Student {sid}", "Demo class", "", ""])
    with open(work / "people.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["external_id", "name", "department", "email", "phone"])
        w.writerows(rows)
    print("enrollment:", enroll_bulk(cfg, work / "people.csv", work / "photos"))

    cap = cv2.VideoCapture(str(video))
    test_video = work / "attendance_half.mp4"
    vw = cv2.VideoWriter(str(test_video), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (info["width"], info["height"]))
    i = 0
    while cap.isOpened():
        ok, fr = cap.read()
        if not ok:
            break
        if i / info["fps"] >= split_t:
            vw.write(fr)
        i += 1
    vw.release()
    res = run_attendance(cfg, test_video, f"classroom {a.clip}", annotate=True)
    roster, unk, _ = session_tables(cfg, res["session_id"])
    print(roster[["external_id", "status", "first_seen_s", "last_seen_s", "confidence", "frames"]].to_string(index=False))
    print(f"enrolled {len(enrolled)}, deliberately NOT enrolled (strangers) {len(held)}; "
          f"unknown face clusters found: {unk.cluster.nunique() if len(unk) else 0}")
    keys = ("frames", "tracks", "accepted_tracks", "review_tracks", "unknown_tracks", "skipped_tracks", "realtime_x")
    print("stats:", {k: res[k] for k in keys})
    print(f"annotated video: {work / 'data' / 'sessions' / str(res['session_id']) / 'annotated.mp4'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download-models").set_defaults(fn=cmd_download_models)
    e = sub.add_parser("export-retinaface")
    e.add_argument("--pth", default=str(MODELS / "Resnet50_Final.pth"))
    e.add_argument("--out", default=str(MODELS / "retinaface_r50.onnx"))
    e.set_defaults(fn=cmd_export_retinaface)
    c = sub.add_parser("prepare-chokepoint", help="download ChokePoint subset, build videos, gallery photos, people.csv")
    c.add_argument("--enroll", action="store_true", help="also create the DB and enroll the subjects")
    c.set_defaults(fn=cmd_prepare_chokepoint)
    k = sub.add_parser("classroom-demo", help="multi-person classroom test on a free Mixkit clip (no labels needed)")
    k.add_argument("--clip", default="24259", help="Mixkit video id (24259 lecture room, 36046 kids table, 23300 students)")
    k.add_argument("--split", type=float, default=0.5, help="fraction of the video used to discover/enroll people")
    k.add_argument("--holdout", type=int, default=1, help="number of discovered people NOT enrolled (strangers)")
    k.add_argument("--profile", default="gpu_accurate")
    k.set_defaults(fn=cmd_classroom_demo)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
