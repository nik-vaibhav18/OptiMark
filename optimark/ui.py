"""OptiMark web UI (Streamlit, runs on localhost, fully offline).  Start with:  optimark ui"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets `streamlit run optimark/ui.py` find the package

from optimark import db  # noqa: E402
from optimark.core import enforce_offline, load_config, setup_logging, verify_models  # noqa: E402
from optimark.pipeline import (IMG_EXT, enroll_person, export_report, run_attendance, session_tables)  # noqa: E402

st.set_page_config(page_title="OptiMark", page_icon="🎯", layout="wide")
COLORS = {"PRESENT": "#d4f4dd", "REVIEW": "#fff3cd", "ABSENT": "#f1f1f1", "REJECTED": "#f8d7da"}


@st.cache_resource
def get_cfg(profile: str):
    cfg = load_config(profile=profile)
    setup_logging(cfg)
    enforce_offline(cfg)
    db.init_db(cfg)
    return cfg


def style_status(df):
    return df.style.apply(lambda r: [f"background-color: {COLORS.get(r['status'], '')}"] * len(r), axis=1)


# ---------------------------------------------------------------------------------- sidebar
base = load_config()
profile = st.sidebar.selectbox("Profile", list(base.profiles), index=list(base.profiles).index(base.profile),
                               help="gpu_accurate = RetinaFace + SFace on GPU.  cpu_fast = YuNet + SFace on CPU.")
cfg = get_cfg(profile)
page = st.sidebar.radio("Page", ["People", "Run Attendance", "Sessions & Reports"])
bad = [k for k, _, s in verify_models(cfg) if s != "OK" and k in (cfg.prof.detector, cfg.prof.embedder)]
st.sidebar.success("Models ready (offline)") if not bad else st.sidebar.error(f"Missing/invalid models: {bad}")
st.sidebar.caption(f"Database: {cfg.db_url.split('///')[-1]}")


# ---------------------------------------------------------------------------------- People
def page_people():
    st.header("People")
    with st.expander("➕ Add or update a person", expanded=False):
        with st.form("add_person", clear_on_submit=True):
            c1, c2 = st.columns(2)
            ext = c1.text_input("ID (employee / roll no) *")
            name = c2.text_input("Full name *")
            dept = c1.text_input("Department")
            email = c2.text_input("Email")
            phone = c1.text_input("Phone")
            files = st.file_uploader("Photos (3-10 clear, frontal, varied photos work best)", type=[e[1:] for e in IMG_EXT],
                                     accept_multiple_files=True)
            go = st.form_submit_button("Enroll")
        if go:
            if not ext or not name or not files:
                st.error("ID, name and at least one photo are required.")
            else:
                up = Path(cfg.paths.data_dir) / "uploads" / ext
                up.mkdir(parents=True, exist_ok=True)
                paths = []
                for f in files:
                    p = up / Path(f.name).name
                    p.write_bytes(f.getvalue())
                    paths.append(p)
                with st.spinner("Detecting faces and computing templates..."):
                    res = enroll_person(cfg, ext.strip(), name.strip(), paths, dept or None, email or None, phone or None)
                ok = sum(r["accepted"] for r in res)
                (st.success if ok else st.error)(f"{ok}/{len(res)} photos accepted for {name}")
                st.dataframe([{**r, "accepted": "✅" if r["accepted"] else "❌"} for r in res], width="stretch")

    q = st.text_input("Search", placeholder="name, ID or department")
    with db.connect(cfg) as s:
        people = db.list_persons(s, query=q)
        rows = [dict(ID=p.external_id, Name=p.full_name, Department=p.department, Active="yes" if p.is_active else "no",
                     Photos=f"{sum(i.accepted for i in p.images)}/{len(p.images)} usable") for p in people]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(f"{len(rows)} people")
    if not people:
        return
    sel = st.selectbox("Details", [p.external_id for p in people])
    with db.connect(cfg) as s:
        p = db.get_person(s, sel)
        c1, c2, c3 = st.columns([3, 1, 1])
        c1.subheader(f"{p.full_name} ({p.external_id})")
        if c2.button("Deactivate" if p.is_active else "Activate"):
            db.set_active(s, sel, not p.is_active); s.commit(); st.rerun()
        if c3.button("Delete", type="secondary"):
            db.delete_person(s, sel); s.commit(); st.rerun()
        cols = st.columns(5)
        for i, img in enumerate(p.images):
            with cols[i % 5]:
                if Path(img.file_path).exists():
                    st.image(img.file_path, width="stretch")
                st.caption("✅ used" if img.accepted else f"❌ {img.reject_reason}")


# ---------------------------------------------------------------------------------- Run attendance
def page_run():
    st.header("Run Attendance")
    with db.connect(cfg) as s:
        n_people = len(db.list_persons(s, active_only=True))
    if n_people == 0:
        st.warning("No people enrolled yet. Add people on the People page first.")
        return
    st.caption(f"{n_people} active people in the database. Profile: **{profile}**")
    src = st.radio("Video source", ["Upload", "File on this computer"], horizontal=True)
    video = None
    if src == "Upload":
        up = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
        if up:
            d = Path(cfg.paths.data_dir) / "uploads" / "videos"
            d.mkdir(parents=True, exist_ok=True)
            video = d / Path(up.name).name
            video.write_bytes(up.getvalue())
    else:
        vids = sorted(p for ext in ("mp4", "avi", "mov", "mkv") for p in Path(cfg.paths.data_dir).rglob(f"*.{ext}")
                      if "sessions" not in p.parts)
        choice = st.selectbox("Video", vids, format_func=lambda p: str(p.relative_to(cfg.paths.data_dir)))
        manual = st.text_input("...or full path")
        video = Path(manual) if manual else choice
    name = st.text_input("Session name", value=f"Session {time.strftime('%Y-%m-%d %H:%M')}")
    c1, c2 = st.columns(2)
    annotate = c1.checkbox("Create annotated video", value=True)
    limit = c2.number_input("Only first N seconds (0 = all)", 0, 100000, 0)
    if st.button("▶ Run", type="primary", disabled=video is None or not Path(str(video)).exists()):
        bar, msg = st.progress(0.0), st.empty()
        try:
            res = run_attendance(cfg, video, name, annotate, lambda f, m: (bar.progress(f), msg.text(m)), limit or None)
        except Exception as e:
            st.error(f"Run failed: {e}")
            return
        bar.progress(1.0)
        st.success(f"Done in {res['elapsed_s']} s ({res['realtime_x']}x real time on {res['provider']}). "
                   f"Open **Sessions & Reports**, session #{res['session_id']}.")
        st.session_state["last_session"] = res["session_id"]
        show_session(res["session_id"])


# ---------------------------------------------------------------------------------- Sessions & reports
def show_session(sid: int):
    roster, unk, info = session_tables(cfg, sid)
    c = st.columns(4)
    c[0].metric("Present", int((roster.status == "PRESENT").sum()))
    c[1].metric("Needs review", int((roster.status == "REVIEW").sum()))
    c[2].metric("Absent", int((roster.status == "ABSENT").sum()))
    c[3].metric("Unknown faces", int(unk.cluster.nunique()) if len(unk) else 0)
    show = roster.drop(columns=["evidence", "attendance_id"])
    st.dataframe(style_status(show), width="stretch", hide_index=True)

    rev = roster[roster.status == "REVIEW"]
    if len(rev):
        st.subheader("Needs human review")
        st.caption("The system is not sure enough to mark these people automatically. Compare the evidence with the person's photos.")
        for _, r in rev.iterrows():
            a, b, c3 = st.columns([1, 3, 2])
            if r["evidence"] and Path(r["evidence"]).exists():
                a.image(r["evidence"], width=140)
            b.write(f"**{r['name']}** ({r['external_id']}), confidence {r['confidence']}, seen {r['first_seen_s']}s to {r['last_seen_s']}s")
            if c3.button("✅ Confirm present", key=f"c{r['attendance_id']}"):
                with db.connect(cfg) as s:
                    db.set_attendance_status(s, int(r["attendance_id"]), db.PRESENT); s.commit()
                st.rerun()
            if c3.button("❌ Not this person", key=f"r{r['attendance_id']}"):
                with db.connect(cfg) as s:
                    db.set_attendance_status(s, int(r["attendance_id"]), db.REJECTED); s.commit()
                st.rerun()
    if len(unk):
        st.subheader("Unknown faces (not in the database)")
        cols = st.columns(6)
        for i, (_, u) in enumerate(unk.drop_duplicates("cluster").iterrows()):
            with cols[i % 6]:
                if u["evidence"] and Path(u["evidence"]).exists():
                    st.image(u["evidence"], width="stretch")
                st.caption(f"cluster {u['cluster']} at {u['first_seen_s']}s")

    st.subheader("Downloads")
    d1, d2, d3 = st.columns(3)
    for col, fmt, mime in ((d1, "csv", "text/csv"), (d2, "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")):
        p = export_report(cfg, sid, fmt)
        col.download_button(f"Download {fmt.upper()}", p.read_bytes(), file_name=p.name, mime=mime)
    ann = Path(cfg.paths.data_dir) / "sessions" / str(sid) / "annotated.mp4"
    if ann.exists():
        d3.download_button("Download annotated video", ann.read_bytes(), file_name=ann.name, mime="video/mp4")
        with st.expander("Watch annotated video"):
            st.video(str(ann))
    with st.expander("Session details"):
        st.json(info)


def page_sessions():
    st.header("Sessions & Reports")
    with db.connect(cfg) as s:
        runs = [(r.id, f"#{r.id}  {r.name}  ({r.status}, {r.started_at:%Y-%m-%d %H:%M})") for r in db.list_sessions(s)]
    if not runs:
        st.info("No sessions yet. Run attendance on a video first.")
        return
    ids = [r[0] for r in runs]
    default = ids.index(st.session_state["last_session"]) if st.session_state.get("last_session") in ids else 0
    sid = st.selectbox("Session", ids, index=default, format_func=dict(runs).get)
    show_session(sid)


{"People": page_people, "Run Attendance": page_run, "Sessions & Reports": page_sessions}[page]()
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
