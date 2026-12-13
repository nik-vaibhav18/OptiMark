"""Pipeline: enrollment, reindex, the attendance run over a video, unknown clustering, CSV/XLSX export,
annotated video and evidence purge. Everything that touches both the vision models and the database lives here."""
from __future__ import annotations

import csv
import logging
import shutil
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import db, vision
from .core import Cfg, sha256_file
from .recognition import ACCEPT, REVIEW, SKIP, UNKNOWN, TrackBuffer, cluster_unknowns, decide, load_gallery

log = logging.getLogger("optimark.pipeline")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
Progress = Callable[[float, str], None]

_models: dict[tuple, tuple] = {}


def get_models(cfg: Cfg) -> tuple[Callable, Callable]:
    """(detect, embed) for the active profile, cached so the UI does not reload ONNX sessions on every click."""
    key = (cfg.root, cfg.profile, cfg.prof.detector, cfg.prof.embedder)
    if key not in _models:
        _models[key] = (vision.load_detector(cfg), vision.load_embedder(cfg))
    return _models[key]


def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)  # also works with unicode paths
    if img is None:
        raise ValueError(f"not a readable image: {path}")
    return img


def _enroll_cfg(cfg: Cfg) -> Cfg:
    """Enrollment photos are judged by face width (enroll.min_face_px), not inter-eye distance."""
    c = Cfg(cfg)
    c["quality"] = Cfg({**cfg.quality, "min_eye_dist_px": 0})
    return c


# ============================================================================ enrollment
def embed_photo(cfg: Cfg, detect: Callable, embed: Callable, bgr: np.ndarray) -> tuple[np.ndarray | None, str, float]:
    """Detect -> single-face check -> quality gate -> embed. Returns (embedding | None, reason, quality)."""
    faces = [f for f in detect(bgr, cfg.enroll.det_long_side) if f.score >= cfg.quality.min_det_score]
    if not faces:
        return None, "no_face_found", 0.0
    if len(faces) > 1 and cfg.enroll.require_single_face:
        big = sorted(faces, key=lambda f: -(f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        a1 = (big[0].box[2] - big[0].box[0]) * (big[0].box[3] - big[0].box[1])
        a2 = (big[1].box[2] - big[1].box[0]) * (big[1].box[3] - big[1].box[1])
        if a2 > 0.35 * a1:   # a clearly dominant face is accepted; two similar-sized faces are ambiguous
            return None, f"multiple_faces({len(faces)})", 0.0
        faces = big[:1]
    f = max(faces, key=lambda f: f.score)
    if f.box[2] - f.box[0] < cfg.enroll.min_face_px:
        return None, f"face_too_small({f.box[2] - f.box[0]:.0f}px<{cfg.enroll.min_face_px})", 0.0
    vision.prepare_faces(bgr, [f], _enroll_cfg(cfg))
    if not f.good:
        return None, f.reject, f.quality
    return embed([f.crop])[0], "", f.quality


def enroll_person(cfg: Cfg, external_id: str, full_name: str, images: list[str | Path], department: str | None = None,
                  email: str | None = None, phone: str | None = None, extra: dict | None = None) -> list[dict]:
    """Add (or update) a person and enroll photos. Every photo is stored; only usable ones create templates."""
    detect, embed = get_models(cfg)
    gal_dir = Path(cfg.paths.data_dir) / "gallery" / external_id
    gal_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with db.connect(cfg) as s:
        p = db.add_person(s, external_id, full_name, department, email, phone, extra)
        known = {i.sha256 for i in p.images}
        for path in images:
            path = Path(path)
            digest = sha256_file(path)
            if digest in known:
                results.append(dict(file=path.name, accepted=False, reason="duplicate_photo", quality=0.0))
                continue
            try:
                bgr = read_image(path)
                emb, reason, q = embed_photo(cfg, detect, embed, bgr)
            except Exception as e:
                emb, reason, q = None, f"unreadable({e})", 0.0
            dest = gal_dir / f"{digest[:12]}{path.suffix.lower()}"
            shutil.copy2(path, dest)
            img = db.add_image(s, p.id, str(dest), digest, emb is not None, reason or None, q)
            if emb is not None:
                db.add_template(s, p.id, img.id, cfg.prof.embedder, emb, q)
            known.add(digest)
            results.append(dict(file=path.name, accepted=emb is not None, reason=reason, quality=round(q, 3)))
        s.commit()
    ok = sum(r["accepted"] for r in results)
    log.info("enrolled %s (%s): %d/%d photos accepted", external_id, full_name, ok, len(results))
    return results


def enroll_bulk(cfg: Cfg, csv_path: str | Path, images_root: str | Path) -> dict:
    """people.csv columns: external_id,name[,department,email,phone]. Photos: <images_root>/<external_id>/*.jpg"""
    root, summary = Path(images_root), {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ext = row["external_id"].strip()
            imgs = sorted(p for p in (root / ext).glob("*") if p.suffix.lower() in IMG_EXT) if (root / ext).is_dir() else []
            if not imgs:
                log.warning("no photos found for %s in %s", ext, root / ext)
            res = enroll_person(cfg, ext, row["name"].strip(), imgs, row.get("department") or None,
                                row.get("email") or None, row.get("phone") or None)
            summary[ext] = dict(photos=len(res), accepted=sum(r["accepted"] for r in res))
    return summary


def reindex(cfg: Cfg, progress: Progress | None = None) -> dict:
    """Re-embed every stored accepted photo with the active embedder (run after switching models)."""
    detect, embed = get_models(cfg)
    n_ok = n_fail = 0
    with db.connect(cfg) as s:
        db.clear_templates(s, cfg.prof.embedder)
        imgs = [i for p in db.list_persons(s) for i in p.images]
        for k, img in enumerate(imgs):
            try:
                emb, reason, q = embed_photo(cfg, detect, embed, read_image(img.file_path))
            except Exception as e:
                emb, reason, q = None, f"unreadable({e})", 0.0
            img.accepted, img.reject_reason, img.quality = emb is not None, reason or None, q
            if emb is not None:
                db.add_template(s, img.person_id, img.id, cfg.prof.embedder, emb, q)
                n_ok += 1
            else:
                n_fail += 1
            if progress:
                progress((k + 1) / len(imgs), f"re-embedding {k + 1}/{len(imgs)}")
        s.commit()
    return dict(templates=n_ok, rejected=n_fail)


# ============================================================================ attendance run
def _evidence_crop(frame: np.ndarray, box: np.ndarray, margin: float = 0.35, min_side: int = 160) -> np.ndarray:
    h, w = frame.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = int(max(0, box[0] - margin * bw)), int(max(0, box[1] - margin * bh))
    x2, y2 = int(min(w, box[2] + margin * bw)), int(min(h, box[3] + margin * bh))
    crop = frame[y1:y2, x1:x2].copy()
    s = min_side / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else crop


def _save_jpg(path: Path, img: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(path))
    return str(path)


def process_video(cfg: Cfg, video: str | Path, gal, progress: Progress | None = None,
                  max_seconds: float | None = None, on_frame=None) -> dict:
    """Vision-only pass (no database writes): detect -> quality -> track -> embed -> per-track decision.
    `on_frame(frame, t, total, matched, live, stats)` is an optional live hook (used by the UI); `live` maps
    track_id -> provisional Decision (None while no good face has been seen yet).
    Returns dict(decisions={track_id: (Decision, TrackBuffer)}, frame_dets, boxes={track_id: [(frame_idx, box)]}, stats)."""
    info = vision.video_info(video)
    detect, embed = get_models(cfg)
    tracker = vision.Tracker(cfg)
    bufs: dict[int, TrackBuffer] = {}
    frame_dets: list[tuple[int, list[tuple[int, np.ndarray, bool]]]] = []   # drawn later on the annotated video
    boxes: dict[int, list[tuple[int, np.ndarray]]] = {}
    decisions: dict[int, tuple] = {}
    stats = dict(frames=0, faces=0, good_faces=0)
    total = min(info["duration"], max_seconds) if max_seconds else info["duration"]
    t_start = time.time()

    def finalize(tid: int) -> None:
        decisions[tid] = (decide(gal, bufs[tid], cfg), bufs.pop(tid))

    for fidx, t, frame in vision.iter_frames(video, cfg.video.sample_fps):
        if max_seconds and t > max_seconds:
            break
        faces = detect(frame)
        vision.prepare_faces(frame, faces, cfg)
        matched = tracker.update(faces)
        to_embed = []
        for tid, f in matched:
            bufs.setdefault(tid, TrackBuffer(cfg.match.buffer_k)).touch(t)
            boxes.setdefault(tid, []).append((fidx, f.box))
            if f.good:
                to_embed.append((tid, f))
        if to_embed:
            embs = embed([f.crop for _, f in to_embed])
            for (tid, f), e in zip(to_embed, embs):
                bufs[tid].add(e, f.quality, t, _evidence_crop(frame, f.box))
        frame_dets.append((fidx, [(tid, f.box, f.good) for tid, f in matched]))
        alive = {tr.id for tr in tracker.tracks}
        for tid in [k for k in bufs if k not in alive]:   # track lost for good -> decide now
            finalize(tid)
        stats["frames"] += 1; stats["faces"] += len(faces); stats["good_faces"] += len(to_embed)
        if on_frame and stats["frames"] % 3 == 0:
            live = {tid: (decide(gal, bufs[tid], cfg) if bufs[tid].embs else None) for tid, _ in matched}
            on_frame(frame, t, total, matched, live, dict(stats, tracks=len(decisions) + len(bufs)))
        if progress and stats["frames"] % 5 == 0:
            done = t / total if total else 0
            el = time.time() - t_start
            progress(min(done, 0.99), f"t={t:.0f}s/{total:.0f}s  elapsed {el:.0f}s  eta {el / max(done, 1e-3) - el:.0f}s")
    for tid in list(bufs):
        finalize(tid)
    elapsed = time.time() - t_start
    stats.update(tracks=len(decisions), elapsed_s=round(elapsed, 1), video_s=round(total, 1),
                 realtime_x=round(total / max(elapsed, 1e-6), 2), provider=cfg.prof.providers[0], profile=cfg.profile)
    return dict(decisions=decisions, frame_dets=frame_dets, boxes=boxes, stats=stats)


def run_attendance(cfg: Cfg, video: str | Path, session_name: str, annotate: bool = False,
                   progress: Progress | None = None, max_seconds: float | None = None, on_frame=None) -> dict:
    """Process one video and write attendance to the database. Returns a summary dict (includes session_id)."""
    video = Path(video)
    vision.video_info(video)  # fail early on unreadable files
    with db.connect(cfg) as s:
        gal = load_gallery(s, cfg)
        if gal.empty:
            raise RuntimeError("the gallery is empty: enroll people first (optimark enroll ...)")
        run = db.create_session(s, session_name, str(video), sha256_file(video), cfg.profile, dict(cfg))
        s.commit()
        sid = run.id
    out_dir = Path(cfg.paths.data_dir) / "sessions" / str(sid)
    stats: dict = {}
    try:
        res = process_video(cfg, video, gal, progress, max_seconds, on_frame)
        stats = res["stats"]
        if progress:
            progress(0.99, "saving attendance")
        labels = _persist(cfg, sid, res["decisions"], gal, out_dir, stats)
        if annotate:
            if progress:
                progress(0.99, "rendering annotated video")
            ann = out_dir / "annotated.mp4"
            write_annotated(video, res["frame_dets"], labels, ann, cfg.video.sample_fps, max_seconds)
            stats["annotated_video"] = str(ann)
        with db.connect(cfg) as s:
            db.finish_session(s, sid, "DONE", stats)
            s.commit()
    except Exception as e:
        with db.connect(cfg) as s:
            db.finish_session(s, sid, "FAILED", {**stats, "error": str(e)})
            s.commit()
        raise
    if progress:
        progress(1.0, "done")
    log.info("session %d done: %s", sid, stats)
    return dict(session_id=sid, **stats)


def _persist(cfg: Cfg, sid: int, decisions: dict, gal, out_dir: Path, stats: dict) -> dict[int, tuple[str, str]]:
    """Write ACCEPT/REVIEW rows (merging tracks of the same person) and clustered UNKNOWN tracks.
    Returns {track_id: (label, kind)} for the annotated video."""
    labels: dict[int, tuple[str, str]] = {}
    unknown = [(tid, d, b) for tid, (d, b) in decisions.items() if d.status == UNKNOWN]
    clusters = cluster_unknowns([d.embedding for _, d, _ in unknown], cfg.match.unknown_cluster_sim) if unknown else []
    stats.update(accepted_tracks=0, review_tracks=0, unknown_tracks=len(unknown), skipped_tracks=0)
    with db.connect(cfg) as s:
        names = {p.id: p for p in db.list_persons(s)}
        for tid, (d, buf) in decisions.items():
            if d.status == SKIP:
                stats["skipped_tracks"] += 1
                labels[tid] = ("", "skip")
            elif d.status in (ACCEPT, REVIEW):
                key = "accepted_tracks" if d.status == ACCEPT else "review_tracks"
                stats[key] += 1
                ev = _save_jpg(out_dir / "evidence" / f"p{d.person_id}_t{tid}.jpg", buf.best_crop)
                db.upsert_attendance(s, sid, d.person_id, db.PRESENT if d.status == ACCEPT else db.REVIEW,
                                     buf.first_t, buf.last_t, d.score, buf.n_good, ev)
                p = names[d.person_id]
                labels[tid] = (f"{p.external_id} {d.score:.2f}", "present" if d.status == ACCEPT else "review")
        for (tid, d, buf), cid in zip(unknown, clusters):
            ev = _save_jpg(out_dir / "unknown" / f"c{cid}_t{tid}.jpg", buf.best_crop)
            db.add_unknown(s, sid, cid, buf.first_t, buf.n_good, d.score, ev)
            labels[tid] = (f"unknown#{cid}", "unknown")
        s.commit()
    return labels


def write_annotated(video: str | Path, frame_dets: list, labels: dict, out_path: Path, sample_fps: float,
                    max_seconds: float | None = None) -> None:
    """Second pass over the video: draw the final identity of every track on the sampled frames."""
    colors = {"present": (60, 200, 60), "review": (0, 165, 255), "unknown": (60, 60, 230), "skip": (170, 170, 170)}
    by_idx = dict(frame_dets)
    writer = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fidx, t, frame in vision.iter_frames(video, sample_fps):
        if max_seconds and t > max_seconds:
            break
        for tid, box, good in by_idx.get(fidx, []):
            text, kind = labels.get(tid, ("", "skip"))
            col = colors.get(kind, colors["skip"])
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            if text:
                cv2.putText(frame, text.encode("ascii", "replace").decode(), (x1, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), sample_fps, (w, h))
        writer.write(frame)
    if writer:
        writer.release()


# ============================================================================ reporting
def session_tables(cfg: Cfg, session_id: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(roster with PRESENT/REVIEW/ABSENT per active person, unknown faces, session info)."""
    with db.connect(cfg) as s:
        run = s.get(db.SessionRun, session_id)
        if run is None:
            raise KeyError(f"no session {session_id}")
        att = {a.person_id: a for a in db.list_attendance(s, session_id)}
        rows = []
        for p in db.list_persons(s, active_only=True):
            a = att.get(p.id)
            rows.append(dict(external_id=p.external_id, name=p.full_name, department=p.department,
                             status=(a.status if a else "ABSENT"),
                             first_seen_s=round(a.first_seen_s, 1) if a else None,
                             last_seen_s=round(a.last_seen_s, 1) if a else None,
                             confidence=round(a.confidence, 3) if a else None, frames=a.n_frames if a else 0,
                             evidence=a.evidence_path if a else None, attendance_id=a.id if a else None))
        unk = pd.DataFrame([dict(cluster=u.cluster_id, first_seen_s=round(u.first_seen_s, 1), frames=u.n_frames,
                                 nearest_enrolled_sim=round(u.best_sim or 0, 3), evidence=u.evidence_path)
                            for u in db.list_unknowns(s, session_id)])
        info = {**(run.stats or {}), "id": run.id, "name": run.name, "video": run.video_path,
                "started": str(run.started_at), "status": run.status, "profile": run.profile}
    return pd.DataFrame(rows), unk, info


def export_report(cfg: Cfg, session_id: int, fmt: str = "xlsx", out: str | Path | None = None) -> Path:
    roster, unk, info = session_tables(cfg, session_id)
    out_dir = Path(cfg.paths.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(out) if out else out_dir / f"attendance_session{session_id}.{fmt}"
    cols = [c for c in roster.columns if c not in ("evidence", "attendance_id")]
    if fmt == "csv":
        roster[cols].to_csv(out, index=False)
    elif fmt == "xlsx":
        with pd.ExcelWriter(out, engine="openpyxl") as xw:
            roster[cols].to_excel(xw, sheet_name="Attendance", index=False)
            (unk.drop(columns=["evidence"], errors="ignore") if len(unk) else pd.DataFrame(columns=["cluster"])
             ).to_excel(xw, sheet_name="Unknown faces", index=False)
            pd.DataFrame(list(info.items()), columns=["key", "value"]).to_excel(xw, sheet_name="Session", index=False)
    else:
        raise ValueError("fmt must be csv or xlsx")
    return out


# ============================================================================ privacy
def purge(cfg: Cfg, all_evidence: bool = False) -> int:
    """Delete evidence crops of sessions older than privacy.evidence_retention_days (or all). Returns files removed."""
    removed = 0
    with db.connect(cfg) as s:
        runs = db.list_sessions(s) if all_evidence else db.old_sessions(s, cfg.privacy.evidence_retention_days)
        for run in runs:
            d = Path(cfg.paths.data_dir) / "sessions" / str(run.id)
            for sub in ("evidence", "unknown"):
                if (d / sub).is_dir():
                    removed += sum(1 for _ in (d / sub).glob("*"))
                    shutil.rmtree(d / sub, ignore_errors=True)
            for a in db.list_attendance(s, run.id):
                a.evidence_path = None
            for u in db.list_unknowns(s, run.id):
                u.evidence_path = None
        s.commit()
    log.info("purged %d evidence files", removed)
    return removed
