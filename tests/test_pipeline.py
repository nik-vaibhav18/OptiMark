"""DB CRUD, config validation, offline guard and an end-to-end run on a short ChokePoint clip (skipped if absent)."""
import json
import socket
from pathlib import Path

import numpy as np
import pytest

from optimark import core, db
from optimark.core import Cfg, enforce_offline, load_config

CP = core.ROOT / "data" / "chokepoint"
HAVE_DATA = (CP / "tests.json").exists() and (CP / "gallery_photos").exists()


def mem_cfg(tmp_path) -> Cfg:
    cfg = load_config()
    cfg.db_url = "sqlite:///:memory:"
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.reports_dir = str(tmp_path / "reports")
    db.get_engine.cache_clear()
    db.init_db(cfg)
    return cfg


def test_config_validation_and_env_override(monkeypatch, tmp_path):
    bad = tmp_path / "bad.yaml"
    import re
    bad.write_text(re.sub(r"(?m)^(\s*t_review:\s*)[0-9.]+", r"\g<1>0.99", (core.ROOT / "config.yaml").read_text()), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)
    monkeypatch.setenv("OPTIMARK__MATCH__T_ACCEPT", "0.51")
    assert load_config().match.t_accept == 0.51
    assert load_config(profile="cpu_fast").prof.detector == "yunet"


def test_db_crud_templates_and_cascade(tmp_path):
    cfg = mem_cfg(tmp_path)
    emb = np.random.default_rng(0).normal(size=128).astype(np.float32)
    with db.connect(cfg) as s:
        p = db.add_person(s, "E1", "Alice", "HR")
        img = db.add_image(s, p.id, "x.jpg", "abc", True, None, 0.9)
        db.add_template(s, p.id, img.id, "sface", emb, 0.9)
        db.add_person(s, "E1", "Alice B", "HR")             # update, not duplicate
        s.commit()
        assert [x.full_name for x in db.list_persons(s)] == ["Alice B"]
        pids, embs = db.load_templates(s, "sface")
        assert pids.tolist() == [p.id] and np.allclose(embs[0], emb)
        assert len(db.load_templates(s, "other_model")[0]) == 0      # templates are tagged per model
        db.set_active(s, "E1", False); s.commit()
        assert len(db.load_templates(s, "sface")[0]) == 0           # inactive people leave the gallery
        db.delete_person(s, "E1"); s.commit()
        assert db.list_persons(s) == []


def test_attendance_merge_one_row_per_person(tmp_path):
    cfg = mem_cfg(tmp_path)
    with db.connect(cfg) as s:
        p = db.add_person(s, "E1", "Alice")
        run = db.create_session(s, "s", "v.mp4", None, "gpu_accurate", {"a": 1})
        db.upsert_attendance(s, run.id, p.id, db.REVIEW, 10, 12, 0.5, 4, "e1.jpg")
        db.upsert_attendance(s, run.id, p.id, db.PRESENT, 3, 20, 0.7, 6, "e2.jpg")   # second track, same person
        s.commit()
        rows = db.list_attendance(s, run.id)
        assert len(rows) == 1
        a = rows[0]
        assert (a.status, a.first_seen_s, a.last_seen_s, a.n_frames, a.evidence_path) == (db.PRESENT, 3, 20, 10, "e2.jpg")


def test_offline_guard_blocks_external_network(tmp_path):
    cfg = load_config()
    cfg.offline = True
    real = socket.socket.connect
    core._guard_on = False
    try:
        enforce_offline(cfg)
        s = socket.socket()
        with pytest.raises(ConnectionError, match="offline"):
            s.connect(("93.184.216.34", 80))
        s.close()
    finally:
        socket.socket.connect = real
        core._guard_on = False


def test_model_manifest_verifies():
    cfg = load_config()
    status = {k: st for k, _, st in core.verify_models(cfg)}
    assert status["sface"] == "OK" and status["yunet"] == "OK"


@pytest.mark.skipif(not HAVE_DATA, reason="run `python scripts/assets.py prepare-chokepoint` first")
@pytest.mark.parametrize("profile", ["gpu_accurate", "cpu_fast"])
def test_end_to_end_short_clip_offline(tmp_path, profile):
    """Enroll the real gallery photos, process the first 45 s of a held-out video with the network blocked, and
    check that attendance is plausible: most marked people are really in the video, nobody absent is marked present."""
    from optimark.evaluate import MIN_GT_FRAMES, parse_gt, subjects_in
    from optimark.pipeline import enroll_bulk, run_attendance, session_tables

    cfg = load_config(profile=profile)
    cfg.db_url = "sqlite:///:memory:"
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.reports_dir = str(tmp_path / "reports")
    cfg.offline = True
    db.get_engine.cache_clear()
    db.init_db(cfg)
    real = socket.socket.connect
    core._guard_on = False
    enforce_offline(cfg)
    try:
        summary = enroll_bulk(cfg, CP / "people.csv", CP / "gallery_photos")
        assert sum(v["accepted"] for v in summary.values()) >= 0.6 * sum(v["photos"] for v in summary.values())
        entry = [e for e in json.loads((CP / "tests.json").read_text()) if e["role"] == "dev"][0]
        res = run_attendance(cfg, entry["video"], "e2e", annotate=True, max_seconds=45)
        roster, unk, info = session_tables(cfg, res["session_id"])
        fmap = json.loads(Path(entry["frames_map"]).read_text())   # video frame index -> ground-truth frame number
        shown = set(fmap[:45 * 30])                                  # frames inside the first 45 s of the video
        gt = {k: v for k, v in parse_gt(entry["gt"][0]).items() if k in shown}
        truth = {s for s, (n, _) in subjects_in(gt).items() if n >= MIN_GT_FRAMES}
        present = set(roster[roster.status == "PRESENT"].external_id)
        assert present, "nobody was marked present"
        assert present <= truth, f"false present: {present - truth}"
        assert Path(info["annotated_video"]).exists()
    finally:
        socket.socket.connect = real
        core._guard_on = False


def test_report_export_csv_and_xlsx(tmp_path):
    """Roster includes ABSENT people; both formats must be written and readable."""
    import openpyxl
    import pandas as pd

    from optimark.pipeline import export_report

    cfg = mem_cfg(tmp_path)
    with db.connect(cfg) as s:
        a, _b = db.add_person(s, "E1", "Alice", "HR"), db.add_person(s, "E2", "Bob", "IT")
        run = db.create_session(s, "s", "v.mp4", None, "gpu_accurate", {})
        db.upsert_attendance(s, run.id, a.id, db.PRESENT, 1.0, 4.0, 0.8, 7, None)
        db.add_unknown(s, run.id, 0, 2.0, 5, 0.3, None)
        db.finish_session(s, run.id, "DONE", {"frames": 10})
        s.commit()
        sid = run.id
    csv_path = export_report(cfg, sid, "csv")
    assert dict(pd.read_csv(csv_path, dtype=str)[["external_id", "status"]].values) == {"E1": "PRESENT", "E2": "ABSENT"}
    wb = openpyxl.load_workbook(export_report(cfg, sid, "xlsx"))
    assert set(wb.sheetnames) == {"Attendance", "Unknown faces", "Session"} and wb["Attendance"].max_row == 3
