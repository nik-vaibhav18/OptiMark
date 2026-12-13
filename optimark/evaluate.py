"""Evaluation on ChokePoint: ground-truth parsing, track -> identity matching, threshold calibration and the report.

Protocol (no leakage): the gallery is built from sequences that are NEVER used for testing. Thresholds are calibrated
on the `dev` videos and the final numbers are reported on the held-out `test` videos.
"""
from __future__ import annotations

import bisect
import json
import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from . import db
from .core import Cfg
from .pipeline import process_video
from .recognition import ACCEPT, REVIEW, SKIP, Gallery, decide, load_gallery, person_scores

log = logging.getLogger("optimark.evaluate")
MIN_GT_FRAMES = 15   # a subject counts as "present in the video" if annotated in at least this many frames


def parse_gt(xml_path: str | Path) -> dict[int, list[tuple[str, tuple[float, float], tuple[float, float]]]]:
    """ChokePoint ground truth -> {frame_number: [(subject_id, left_eye_xy, right_eye_xy)]}."""
    p = Path(xml_path)
    if p.stat().st_size > 20_000_000:
        raise ValueError(f"unexpectedly large ground-truth file: {p}")
    out: dict[int, list] = {}
    for fr in ET.parse(p).getroot().iter("frame"):
        people = []
        for per in fr.iter("person"):
            le, re_ = per.find("leftEye"), per.find("rightEye")
            if le is not None and re_ is not None:
                people.append((per.get("id"), (float(le.get("x")), float(le.get("y"))),
                               (float(re_.get("x")), float(re_.get("y")))))
        if people:
            out[int(fr.get("number"))] = people
    return out


def subjects_in(gt: dict) -> dict[str, tuple[int, int]]:
    """{subject_id: (n_annotated_frames, first_frame)}"""
    cnt: Counter = Counter()
    first: dict[str, int] = {}
    for fno, people in gt.items():
        for pid, _, _ in people:
            cnt[pid] += 1
            first[pid] = min(first.get(pid, fno), fno)
    return {k: (cnt[k], first[k]) for k in cnt}


def track_truth(boxes: list, gt: dict) -> str | None:
    """True subject of a track = majority of GT eye positions that fall inside its boxes (needs >=50% agreement)."""
    votes: Counter = Counter()
    n = 0
    for fidx, box in boxes:
        for pid, le, re_ in gt.get(fidx, []):
            mx, my = (le[0] + re_[0]) / 2, (le[1] + re_[1]) / 2
            if box[0] <= mx <= box[2] and box[1] <= my <= box[3]:
                votes[pid] += 1
                n += 1
    if not votes:
        return None
    pid, k = votes.most_common(1)[0]
    return pid if k >= 0.5 * n and k >= 2 else None


def _with_thresholds(cfg: Cfg, t_accept: float, t_review: float) -> Cfg:
    c = Cfg(cfg)
    c["match"] = Cfg({**cfg.match, "t_accept": t_accept, "t_review": t_review})
    return c


def collect_tracks(cfg: Cfg, entries: list[dict], gal: Gallery, ext_of: dict[int, str], progress=print) -> list[dict]:
    """Run the vision pipeline once per video and keep what is needed to re-decide with any threshold."""
    recs = []
    for e in entries:
        gts = [parse_gt(p) for p in e["gt"]]
        gt = {}
        for g in gts:
            gt.update(g)
        subj = {k: v for k, v in subjects_in(gt).items() if v[0] >= MIN_GT_FRAMES}
        progress(f"  processing {e['name']} ({e['role']}) ...")
        res = process_video(cfg, e["video"], gal, None, e.get("max_seconds"))
        # video frame index -> ground-truth frame number (some sequences skip numbers)
        fmap = json.loads(Path(e["frames_map"]).read_text()) if e.get("frames_map") and Path(e["frames_map"]).exists() else None
        tracks = []
        for tid, (d, buf) in res["decisions"].items():
            bx = [((fmap[i] if fmap and i < len(fmap) else i), b) for i, b in res["boxes"][tid]]
            tracks.append(dict(tid=tid, true=track_truth(bx, gt), buf=buf, n_boxes=len(bx)))
        progress(f"    {res['stats']['tracks']} tracks, {res['stats']['frames']} frames, {res['stats']['realtime_x']}x realtime")
        recs.append(dict(entry=e, subjects=subj, tracks=tracks, stats=res["stats"], fmap=fmap))
    return recs


def score_tracks(gal: Gallery, tracks: list[dict], ext_of: dict[int, str], n_min: int) -> tuple[list[float], list[float]]:
    """Genuine / impostor fused scores per track (tracks with a known true subject and enough good frames)."""
    genuine, impostor = [], []
    for t in tracks:
        if t["true"] is None or t["buf"].n_good < n_min or not t["buf"].embs:
            continue
        sc = person_scores(gal, t["buf"].fused()[None])[0]
        exts = [ext_of[int(p)] for p in gal.people]
        if t["true"] in exts:
            i = exts.index(t["true"])
            genuine.append(float(sc[i]))
            if len(sc) > 1:
                impostor.append(float(np.delete(sc, i).max()))
        else:   # stranger: any enrolled person above threshold would be a false accept
            impostor.append(float(sc.max()))
    return genuine, impostor


def calibrate(genuine: list[float], impostor: list[float], target_far: float) -> dict:
    """t_accept: smallest threshold with impostor-track false-accept rate <= target_far (data-driven, small-sample safe).
    t_review: 95th percentile of impostor scores (anything below is almost surely not an enrolled person)."""
    imp = np.sort(np.asarray(impostor))
    if len(imp) == 0:
        return dict(ok=False, note="no impostor tracks available")
    q = float(np.quantile(imp, 1 - target_far))
    t_acc = max(q, float(imp.max()) if len(imp) * target_far < 1 else q) + 0.005
    t_rev = min(float(np.quantile(imp, 0.95)) + 0.005, t_acc)
    gen = np.asarray(genuine)
    return dict(ok=True, t_accept=round(t_acc, 3), t_review=round(t_rev, 3), n_genuine=len(gen), n_impostor=len(imp),
                genuine_mean=round(float(gen.mean()), 3) if len(gen) else None,
                genuine_p10=round(float(np.quantile(gen, 0.1)), 3) if len(gen) else None,
                impostor_mean=round(float(imp.mean()), 3), impostor_p95=round(float(np.quantile(imp, 0.95)), 3),
                impostor_max=round(float(imp.max()), 3),
                genuine_above_t_accept=round(float((gen >= t_acc).mean()), 3) if len(gen) else None)


def metrics_for(cfg: Cfg, gal: Gallery, rec: dict, ext_of: dict[int, str]) -> dict:
    """Re-decide every track with cfg's thresholds and compare the resulting attendance to ground truth."""
    enrolled = {ext_of[int(p)] for p in gal.people}
    expected = {s for s in rec["subjects"] if s in enrolled}
    strangers = {s for s in rec["subjects"] if s not in enrolled}
    present, review = {}, {}
    wrong_accept = unlabeled_accept = n_unknown_enrolled = 0
    first_err = []
    for t in rec["tracks"]:
        d = decide(gal, t["buf"], cfg)
        if d.status == SKIP:
            continue
        ext = ext_of[d.person_id] if d.person_id is not None else None
        if d.status == ACCEPT:
            present.setdefault(ext, t)
            if t["true"] is not None and t["true"] != ext:
                wrong_accept += 1
            elif t["true"] is None:
                unlabeled_accept += 1
        elif d.status == REVIEW:
            review.setdefault(ext, t)
        elif t["true"] in enrolled:
            n_unknown_enrolled += 1
    P, R = set(present), set(review) - set(present)
    hits = expected & P
    for e in hits:
        first_no = rec["subjects"][e][1]
        fm = rec.get("fmap")
        gt_first = (bisect.bisect_left(fm, first_no) if fm else first_no) / 30.0   # video time of first annotation
        first_err.append(present[e]["buf"].first_t - gt_first)
    return dict(video=rec["entry"]["name"], role=rec["entry"]["role"], expected=len(expected), strangers=len(strangers),
                present=len(P), true_present=len(hits), recall=len(hits) / len(expected) if expected else float("nan"),
                false_present=len(P - expected), false_present_ids=sorted(P - expected),
                review_expected=len((expected - P) & R), review_other=len(R - expected),
                missed=sorted(expected - P - R), wrong_accept_tracks=wrong_accept, unlabeled_accept=unlabeled_accept,
                enrolled_tracks_unknown=n_unknown_enrolled, mean_first_seen_err_s=float(np.mean(first_err)) if first_err else None,
                realtime_x=rec["stats"]["realtime_x"], tracks=rec["stats"]["tracks"])


def apply_thresholds(config_path: Path, t_accept: float, t_review: float) -> None:
    """Write calibrated thresholds into config.yaml, keeping the comments."""
    txt = config_path.read_text(encoding="utf-8")
    txt = re.sub(r"(?m)^(\s*t_accept:\s*)[0-9.]+", rf"\g<1>{t_accept}", txt)
    txt = re.sub(r"(?m)^(\s*t_review:\s*)[0-9.]+", rf"\g<1>{t_review}", txt)
    config_path.write_text(txt, encoding="utf-8")


def run_eval(cfg: Cfg, manifest: str | Path, apply: bool = False, progress=print) -> Path:
    entries = json.loads(Path(manifest).read_text(encoding="utf-8"))
    with db.connect(cfg) as s:
        gal = load_gallery(s, cfg)
        ext_of = {p.id: p.external_id for p in db.list_persons(s)}
    if gal.empty:
        raise RuntimeError("gallery is empty: run `python scripts/assets.py prepare-chokepoint` first")
    recs = collect_tracks(cfg, entries, gal, ext_of, progress)

    dev = [t for r in recs if r["entry"]["role"] == "dev" for t in r["tracks"]]
    gen, imp = score_tracks(gal, dev, ext_of, cfg.match.n_min)
    cal = calibrate(gen, imp, cfg.eval.target_far)
    t_acc, t_rev = (cal["t_accept"], cal["t_review"]) if cal.get("ok") else (cfg.match.t_accept, cfg.match.t_review)
    final = _with_thresholds(cfg, t_acc, t_rev)
    rows = [metrics_for(final, gal, r, ext_of) for r in recs]
    base_rows = [metrics_for(cfg, gal, r, ext_of) for r in recs]
    if apply and cal.get("ok"):
        apply_thresholds(Path(cfg.root) / "config.yaml", t_acc, t_rev)
        progress(f"applied t_accept={t_acc} t_review={t_rev} to config.yaml")

    out = Path(cfg.paths.reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval_{date.today().isoformat()}_{cfg.profile}.md"
    path.write_text(_report(cfg, cal, rows, base_rows, recs), encoding="utf-8")
    (out / f"eval_{date.today().isoformat()}_{cfg.profile}.json").write_text(
        json.dumps(dict(calibration=cal, results=rows, config_thresholds=base_rows), indent=2, default=str), encoding="utf-8")
    return path


def _agg(rows: list[dict]) -> dict:
    exp = sum(r["expected"] for r in rows)
    tp = sum(r["true_present"] for r in rows)
    return dict(expected=exp, true_present=tp, recall=tp / exp if exp else float("nan"),
                false_present=sum(r["false_present"] for r in rows), review_expected=sum(r["review_expected"] for r in rows),
                wrong_accept=sum(r["wrong_accept_tracks"] for r in rows))


def _table(rows: list[dict]) -> str:
    h = "| video | role | expected | present (TP) | recall | false present | review (expected/other) | missed | speed |\n|---|---|---|---|---|---|---|---|---|\n"
    for r in rows:
        h += (f"| {r['video']} | {r['role']} | {r['expected']} | {r['true_present']} | {r['recall']:.0%} | {r['false_present']} "
              f"{r['false_present_ids'] or ''} | {r['review_expected']}/{r['review_other']} | {', '.join(r['missed']) or '-'} | {r['realtime_x']}x |\n")
    return h


def _report(cfg: Cfg, cal: dict, rows: list[dict], base_rows: list[dict], recs: list[dict]) -> str:
    test = [r for r in rows if r["role"] == "test"]
    a, d = _agg(test), _agg([r for r in rows if r["role"] == "dev"])
    speeds = [r["stats"]["realtime_x"] for r in recs]
    return f"""# OptiMark evaluation: ChokePoint ({date.today().isoformat()})

Profile `{cfg.profile}` ({cfg.prof.detector} + {cfg.prof.embedder}, provider {cfg.prof.providers[0]}), sampling {cfg.video.sample_fps} fps.

## Protocol
- Gallery: photos cut from sequences that are never used for testing (no leakage).
- `dev` videos calibrate the thresholds; `test` videos are held out and report the final numbers.
- "Expected" = enrolled subjects annotated in >= {MIN_GT_FRAMES} frames of the video. "Strangers" = annotated subjects who are not enrolled.
- False present = a person marked PRESENT who is not expected (a stranger mis-matched to an enrolled person, or an enrolled person who is absent).

## Calibrated thresholds (target false-accept rate {cfg.eval.target_far})
```json
{json.dumps(cal, indent=2)}
```
Thresholds used below: t_accept={cal.get('t_accept', cfg.match.t_accept)}, t_review={cal.get('t_review', cfg.match.t_review)}.

## Held-out TEST results
**Recall {a['recall']:.1%}** ({a['true_present']}/{a['expected']}), **false present {a['false_present']}**, wrongly accepted tracks {a['wrong_accept']}, extra people sent to REVIEW (not accepted but flagged correctly) {a['review_expected']}.

{_table([r for r in rows if r['role'] == 'test'])}
## DEV results (used for calibration, optimistic)
Recall {d['recall']:.1%} ({d['true_present']}/{d['expected']}), false present {d['false_present']}.

{_table([r for r in rows if r['role'] == 'dev'])}
## With the thresholds currently in config.yaml (t_accept={cfg.match.t_accept}, t_review={cfg.match.t_review})
{_table(base_rows)}
## Speed
Processing speed (video seconds per wall-clock second) per video: {', '.join(f'{x}x' for x in speeds)}.
Mean first-seen error vs ground truth (seconds): {', '.join(f"{r['mean_first_seen_err_s']:.1f}" for r in rows if r['mean_first_seen_err_s'] is not None)}.

## Notes
- ChokePoint is a corridor-portal dataset (800x600, faces ~20-80 px); real room CCTV should be re-tuned after approval.
- ChokePoint is licensed for non-commercial research and is used for internal evaluation only.
"""
