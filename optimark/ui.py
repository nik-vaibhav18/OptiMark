"""OptiMark web UI (Streamlit, runs on localhost, fully offline).  Start with:  optimark ui

Layout: sidebar (profile, navigation, system status) + three pages: People, Run Attendance, Sessions & Reports.
A video run executes in a background thread, so the page stays responsive and shows live progress."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets `streamlit run optimark/ui.py` find the package

from optimark import db  # noqa: E402
from optimark.core import enforce_offline, load_config, setup_logging, verify_models  # noqa: E402
from optimark.pipeline import IMG_EXT, enroll_person, export_report, run_attendance, session_tables  # noqa: E402
from optimark.vision import video_info  # noqa: E402

st.set_page_config(page_title="OptiMark | Face Attendance", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

VIDEO_EXT = ("mp4", "avi", "mov", "mkv")
STAGES = ["Loading models", "Detecting & tracking faces", "Recognising people", "Saving attendance", "Rendering video", "Done"]
ROW_COLORS = {"PRESENT": "#dcfce7", "REVIEW": "#fef3c7", "ABSENT": "#f3f4f6", "REJECTED": "#fee2e2"}
BOX_COLORS = {"present": (94, 197, 34), "review": (11, 158, 245), "unknown": (68, 68, 239), "pending": (175, 163, 156)}  # BGR

CSS = """
<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 1.4rem; max-width: 1280px;}
.hero {background: linear-gradient(120deg,#4338ca 0%,#7c3aed 55%,#db2777 100%); border-radius: 18px; padding: 26px 32px;
       color: #fff; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {margin: 0; font-size: 2rem; color: #fff; padding: 0;}
.hero p {margin: 6px 0 0 0; opacity: .9; font-size: 1.02rem;}
.stat {background: #fff; border: 1px solid #e5e7eb; border-radius: 14px; padding: 14px 18px; box-shadow: 0 1px 3px rgba(0,0,0,.05);}
.stat .v {font-size: 1.9rem; font-weight: 700; line-height: 1.1; color: #111827;}
.stat .l {font-size: .8rem; color: #6b7280; text-transform: uppercase; letter-spacing: .05em;}
.stat.green .v {color: #16a34a;} .stat.amber .v {color: #d97706;} .stat.red .v {color: #dc2626;} .stat.indigo .v {color: #4f46e5;}
.steps {display: flex; gap: 8px; flex-wrap: wrap; margin: 6px 0 14px 0;}
.step {padding: 6px 14px; border-radius: 999px; font-size: .85rem; background: #f3f4f6; color: #6b7280; border: 1px solid #e5e7eb;}
.step.now {background: #eef2ff; color: #4338ca; border-color: #818cf8; font-weight: 600; animation: pulse 1.2s infinite;}
.step.done {background: #dcfce7; color: #166534; border-color: #86efac;}
@keyframes pulse {0%,100% {box-shadow: 0 0 0 0 rgba(99,102,241,.45);} 50% {box-shadow: 0 0 0 6px rgba(99,102,241,0);}}
.person {display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; margin-bottom: 6px;
         border-radius: 10px; border: 1px solid #e5e7eb; background: #fff;}
.person.ok {border-left: 5px solid #22c55e;} .person.maybe {border-left: 5px solid #f59e0b;}
.person .n {font-weight: 600; color: #111827;} .person .s {color: #6b7280; font-size: .85rem;}
.log {font-family: ui-monospace, Consolas, monospace; font-size: .82rem; background: #0f172a; color: #e2e8f0; border-radius: 10px;
      padding: 10px 14px; max-height: 190px; overflow-y: auto; line-height: 1.55;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600;}
.pill.ok {background:#dcfce7; color:#166534;} .pill.no {background:#fee2e2; color:#991b1b;}
section[data-testid="stSidebar"] {background: #f8fafc; border-right: 1px solid #e5e7eb;}
</style>
"""


# ================================================================================ shared helpers
@st.cache_resource
def get_cfg(profile: str):
    cfg = load_config(profile=profile)
    setup_logging(cfg)
    enforce_offline(cfg)
    db.init_db(cfg)
    return cfg


@st.cache_resource
def job_store() -> dict:
    """Process-wide slot for the current/last video run, so a browser refresh does not lose it."""
    return {"job": None}


def stat(label: str, value, tone: str = "") -> str:
    return f'<div class="stat {tone}"><div class="v">{value}</div><div class="l">{label}</div></div>'


def hero(title: str, sub: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def style_status(df):
    fmt = {"first_seen_s": "{:.1f}", "last_seen_s": "{:.1f}", "confidence": "{:.2f}"}
    return (df.style.apply(lambda r: [f"background-color: {ROW_COLORS.get(r['status'], '')}"] * len(r), axis=1)
            .format({k: v for k, v in fmt.items() if k in df.columns}, na_rep=""))


def mmss(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def save_upload(upload, folder: Path) -> Path:
    """Write an uploaded file to disk (skipped when an identical copy is already there)."""
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / Path(upload.name).name
    if not dest.exists() or dest.stat().st_size != upload.size:
        dest.write_bytes(upload.getbuffer())
    return dest


# ================================================================================ sidebar
st.markdown(CSS, unsafe_allow_html=True)
base = load_config()
st.sidebar.markdown("## 🎯 OptiMark")
st.sidebar.caption("Video face-recognition attendance")
profile = st.sidebar.selectbox("Engine profile", list(base.profiles), index=list(base.profiles).index(base.profile),
                               help="gpu_accurate = RetinaFace + SFace on the GPU (best accuracy).  "
                                    "cpu_fast = YuNet + SFace on the CPU (no GPU needed).")
cfg = get_cfg(profile)
page = st.sidebar.radio("Navigate", ["👥  People", "🎥  Run Attendance", "📊  Sessions & Reports"], label_visibility="collapsed")
bad = [k for k, _, s in verify_models(cfg) if s != "OK" and k in (cfg.prof.detector, cfg.prof.embedder)]
if bad:
    st.sidebar.error(f"Missing or invalid models: {bad}")
else:
    st.sidebar.success("Models verified · offline", icon="✅")
with db.connect(cfg) as _s:
    _n_people, _n_sessions = len(db.list_persons(_s, active_only=True)), len(db.list_sessions(_s))
st.sidebar.markdown(f"**{_n_people}** people enrolled · **{_n_sessions}** sessions")
st.sidebar.caption(f"Detector: {cfg.prof.detector} · Embedder: {cfg.prof.embedder}")
st.sidebar.caption(f"Database: {cfg.db_url.split('///')[-1]}")


# ================================================================================ People
def enroll_form() -> None:
    st.markdown("Add one person with a few clear photos. Frontal, well-lit photos from different days work best.")
    with st.form("add_person", clear_on_submit=True):
        c1, c2 = st.columns(2)
        ext = c1.text_input("ID (employee / roll no) *")
        name = c2.text_input("Full name *")
        dept = c1.text_input("Department")
        email = c2.text_input("Email")
        phone = c1.text_input("Phone")
        files = st.file_uploader("Photos (3-10 recommended)", type=[e.lstrip(".") for e in IMG_EXT], accept_multiple_files=True)
        go = st.form_submit_button("Enroll person", type="primary")
    if not go:
        return
    if not ext.strip() or not name.strip() or not files:
        st.error("ID, name and at least one photo are required.")
        return
    paths = [save_upload(f, Path(cfg.paths.data_dir) / "uploads" / ext.strip()) for f in files]
    with st.status(f"Enrolling {name}: finding faces in {len(paths)} photo(s)...", expanded=True) as status:
        res = enroll_person(cfg, ext.strip(), name.strip(), paths, dept or None, email or None, phone or None)
        ok = sum(r["accepted"] for r in res)
        cols = st.columns(min(len(res), 5))
        for i, (r, p) in enumerate(zip(res, paths)):
            with cols[i % len(cols)]:
                st.image(str(p), width="stretch")
                st.caption("✅ face accepted" if r["accepted"] else f"❌ {r.get('reject_reason') or r.get('reason') or 'rejected'}")
        status.update(label=f"{name}: {ok} of {len(res)} photos usable", state="complete" if ok else "error")
    (st.success if ok else st.error)(f"{ok}/{len(res)} photos accepted for {name}." + ("" if ok else " Try clearer frontal photos."))


def people_directory() -> None:
    q = st.text_input("Search", placeholder="Type a name, ID or department", label_visibility="collapsed")
    with db.connect(cfg) as s:
        people = db.list_persons(s, query=q)
        rows = [dict(ID=p.external_id, Name=p.full_name, Department=p.department, Active="yes" if p.is_active else "no",
                     Photos=f"{sum(i.accepted for i in p.images)}/{len(p.images)} usable") for p in people]
    if not rows:
        st.info("No people match. Use the **Add person** tab to enroll someone.")
        return
    st.dataframe(rows, width="stretch", hide_index=True, height=min(80 + 35 * len(rows), 380))
    sel = st.selectbox("Open a person", [p.external_id for p in people],
                       format_func=lambda e: next(f"{r['Name']} ({r['ID']})" for r in rows if r["ID"] == e))
    with db.connect(cfg) as s:
        p = db.get_person(s, sel)
        c1, c2, c3 = st.columns([4, 1, 1])
        c1.subheader(f"{p.full_name}  ·  {p.external_id}")
        c1.caption(" · ".join(x for x in (p.department, p.email, p.phone) if x) or "no extra details")
        if c2.button("Deactivate" if p.is_active else "Activate", width="stretch"):
            db.set_active(s, sel, not p.is_active)
            s.commit()
            st.rerun()
        if c3.button("Delete", width="stretch"):
            db.delete_person(s, sel)
            s.commit()
            st.rerun()
        if p.images:
            cols = st.columns(6)
            for i, img in enumerate(p.images):
                with cols[i % 6]:
                    if Path(img.file_path).exists():
                        st.image(img.file_path, width="stretch")
                    st.caption("✅ used for matching" if img.accepted else f"❌ {img.reject_reason}")


def page_people() -> None:
    hero("People", "The enrolled database. Attendance is marked only for people listed here.")
    c = st.columns(3)
    with db.connect(cfg) as s:
        persons = db.list_persons(s)
        usable = sum(sum(i.accepted for i in p.images) for p in persons)
        active = sum(p.is_active for p in persons)
    c[0].markdown(stat("People", len(persons), "indigo"), unsafe_allow_html=True)
    c[1].markdown(stat("Active", active, "green"), unsafe_allow_html=True)
    c[2].markdown(stat("Usable face photos", usable), unsafe_allow_html=True)
    st.write("")
    t1, t2 = st.tabs(["📋 Directory", "➕ Add person"])
    with t1:
        people_directory()
    with t2:
        enroll_form()


# ================================================================================ Run attendance: background job
class Cancelled(Exception):
    pass


def _draw_preview(frame, matched, live, seen, names):
    h, w = frame.shape[:2]
    scale = 880 / w if w > 880 else 1.0
    img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale != 1.0 else frame.copy()
    for tid, f in matched:
        d = live.get(tid)
        if d is not None and d.status == "ACCEPT":
            kind, label = "present", f"{names.get(d.person_id, ('?', '?'))[1]}  {d.score:.2f}"
        elif d is not None and d.status == "REVIEW":
            kind, label = "review", f"maybe {names.get(d.person_id, ('?', '?'))[1]}  {d.score:.2f}"
        elif d is not None and d.status == "UNKNOWN" and seen.get(tid, 0) >= 4:
            kind, label = "unknown", "unknown person"
        else:
            kind, label = "pending", "analysing..."
        x1, y1, x2, y2 = (f.box * scale).astype(int)
        col = BOX_COLORS[kind]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(y1 - th - 8, 0)), (x1 + tw + 8, max(y1, th + 8)), col, -1)
        cv2.putText(img, label, (x1 + 4, max(y1 - 4, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def start_job(video: Path, name: str, annotate: bool, limit: int) -> None:
    with db.connect(cfg) as s:
        names = {p.id: (p.external_id, p.full_name) for p in db.list_persons(s, active_only=True)}
    job = SimpleNamespace(video=video, name=name, stage=0, frac=0.0, msg="starting", preview=None, stats={}, people={},
                          unknown_tids=set(), seen={}, log=[], started=time.time(), t=0.0, total=0.0, result=None,
                          error=None, preview_t=0.0, cancel=False, finished=False, names=names, ended=None)

    def say(text: str) -> None:
        job.log.append(f"{mmss(job.t)}  {text}")

    def progress(frac: float, msg: str) -> None:
        job.frac, job.msg = frac, msg
        if "saving" in msg:
            job.stage = 3
        elif "rendering" in msg:
            job.stage = 4
        if job.cancel:
            raise Cancelled()

    def on_frame(frame, t, total, matched, live, stats) -> None:
        if job.cancel:
            raise Cancelled()
        job.t, job.total, job.stats = t, total, stats
        job.stage = 2 if (job.people or job.unknown_tids) else 1
        for tid, _ in matched:
            job.seen[tid] = job.seen.get(tid, 0) + 1
        for tid, d in live.items():
            if d is None:
                continue
            if d.status in ("ACCEPT", "REVIEW"):
                ident, label = job.names.get(d.person_id, ("?", f"person {d.person_id}"))
                old = job.people.get(d.person_id)
                if old is None:
                    say(("✅ recognised " if d.status == "ACCEPT" else "🟠 possible match: ") + f"{label} ({d.score:.2f})")
                elif old["status"] == "REVIEW" and d.status == "ACCEPT":
                    say(f"✅ confirmed {label} ({d.score:.2f})")
                if old is None or d.score >= old["score"] or d.status == "ACCEPT":
                    job.people[d.person_id] = dict(id=ident, name=label, score=d.score, status=d.status,
                                                   first=old["first"] if old else t)
            elif d.status == "UNKNOWN" and job.seen.get(tid, 0) >= 4 and tid not in job.unknown_tids:
                job.unknown_tids.add(tid)
                say("🔴 a face that is not in the database")
        if matched or job.preview is None or t - job.preview_t > 1.5:   # keep showing the last frame that had faces
            job.preview, job.preview_t = _draw_preview(frame, matched, live, job.seen, job.names), t

    def work() -> None:
        try:
            job.stage, job.msg = 0, "loading models"
            say("Starting. Loading models (first run only)...")
            job.result = run_attendance(cfg, video, name, annotate, progress, limit or None, on_frame)
            job.stage, job.frac = 5, 1.0
            say("Finished. Results saved.")
        except Cancelled:
            job.error = "Cancelled by user."
        except Exception as e:  # shown in the UI
            job.error = f"{type(e).__name__}: {e}"
        finally:
            job.finished, job.ended = True, time.time()

    job.thread = threading.Thread(target=work, daemon=True)
    job.thread.start()
    job_store()["job"] = job


def stepper(stage: int, finished: bool) -> str:
    out = []
    for i, s in enumerate(STAGES):
        cls = "done" if (i < stage or (finished and i <= stage)) else ("now" if i == stage else "")
        out.append(f'<span class="step {cls}">{"✓ " if cls == "done" else ""}{s}</span>')
    return f'<div class="steps">{"".join(out)}</div>'


def render_job(job) -> None:
    el = (job.ended or time.time()) - job.started
    st.markdown(stepper(job.stage, job.finished and not job.error), unsafe_allow_html=True)
    eta = job.msg.split("eta ")[-1] if job.msg.startswith("t=") and not job.finished else ""
    what = "Analysing video" if job.msg.startswith("t=") else job.msg.capitalize()
    st.progress(min(max(job.frac, 0.0), 1.0), text=f"{what}  ·  video {mmss(job.t)} / {mmss(job.total)}  ·  elapsed {mmss(el)}"
                + (f"  ·  about {eta} left" if eta else ""))
    left, right = st.columns([3, 2])
    with left:
        if job.preview is not None:
            st.image(job.preview, caption="Live view: what the system sees right now", width="stretch")
        else:
            st.info("Warming up the models... the first frame appears in a few seconds.")
    with right:
        sts = job.stats or {}
        a, b = st.columns(2)
        a.markdown(stat("Faces seen", sts.get("faces", 0)), unsafe_allow_html=True)
        b.markdown(stat("Tracks", sts.get("tracks", 0)), unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2)
        a.markdown(stat("Identified", sum(p["status"] == "ACCEPT" for p in job.people.values()), "green"), unsafe_allow_html=True)
        b.markdown(stat("Unknown", len(job.unknown_tids), "red"), unsafe_allow_html=True)
        st.write("")
        st.markdown("**Recognised so far**")
        if not job.people:
            st.caption("Nobody yet. A person is confirmed once several good frames agree.")
        for p in sorted(job.people.values(), key=lambda x: x["first"]):
            ok = p["status"] == "ACCEPT"
            st.markdown(f'<div class="person {"ok" if ok else "maybe"}"><span><span class="n">{p["name"]}</span> '
                        f'<span class="s">{p["id"]} · first seen {mmss(p["first"])}</span></span>'
                        f'<span class="pill {"ok" if ok else "no"}">{"present" if ok else "checking"} {p["score"]:.2f}</span></div>',
                        unsafe_allow_html=True)
    st.markdown("**Activity**")
    lines = "<br>".join(job.log[-40:][::-1]) or "waiting..."
    st.markdown(f'<div class="log">{lines}</div>', unsafe_allow_html=True)


def job_panel() -> None:
    """Live view of the running job. Used as a self-refreshing fragment; hands over to a full page rerun when it ends."""
    job = job_store()["job"]
    if job is None or job.finished:
        st.rerun()
    st.subheader("Live processing")
    if st.button("⏹ Stop this run", key="stop"):
        job.cancel = True
    render_job(job)


def start_new() -> None:
    job_store()["job"] = None


def page_run() -> None:
    hero("Run Attendance", "Give it a recording. It finds every enrolled person who appears and marks them present.")
    job = job_store()["job"]
    if job is not None:
        # the fragment re-draws itself every 0.7 s while the video is being processed, without blocking the page
        if not job.finished:
            st.fragment(run_every=0.7)(job_panel)()
        else:
            st.subheader("Run summary")
            render_job(job)
            if job.error:
                st.error(job.error)
            else:
                r = job.result
                st.success(f"Done in {r['elapsed_s']} s  ·  {r['realtime_x']}× real time on {r['provider']}  ·  saved as session #{r['session_id']}")
                st.session_state["last_session"] = r["session_id"]
                show_session(r["session_id"], key="run")
            st.button("🔄 Start a new run", on_click=start_new, type="primary")
        return

    if _n_people == 0:
        st.warning("No people enrolled yet. Add people on the **People** page first.")
        return

    st.markdown("##### 1 · Choose a video")
    t_up, t_disk = st.tabs(["⬆️ Upload a video", "📁 Pick a file on this computer"])
    video = None
    with t_up:
        up = st.file_uploader("Drag and drop a video here (MP4, AVI, MOV or MKV)", type=list(VIDEO_EXT), key="vid_up")
        if up is not None:
            video = save_upload(up, Path(cfg.paths.data_dir) / "uploads" / "videos")
    with t_disk:
        vids = sorted(p for ext in VIDEO_EXT for p in Path(cfg.paths.data_dir).rglob(f"*.{ext}") if "sessions" not in p.parts)
        choice = st.selectbox("Videos found in the data folder", vids, index=None, placeholder="Select a video...",
                              format_func=lambda p: str(p.relative_to(cfg.paths.data_dir)))
        manual = st.text_input("...or paste a full path", placeholder=r"C:\videos\classroom.mp4")
        if manual.strip():
            video = Path(manual.strip().strip('"'))
        elif choice is not None and up is None:
            video = choice
    if video is not None and not video.exists():
        st.error(f"File not found: {video}")
        video = None
    if video is not None:
        try:
            vi = video_info(video)
        except OSError as e:
            st.error(f"This file cannot be read as a video: {e}")
            video = None
    if video is not None:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.video(str(video))
        with c2:
            st.markdown(f"**{video.name}**")
            st.markdown(f"- Length: **{mmss(vi['duration'])}**\n- Resolution: **{vi['width']} × {vi['height']}**\n- Frame rate: **{vi['fps']:.0f} fps**")
            st.caption(f"The system samples {cfg.video.sample_fps:g} frames per second, so about "
                       f"{int(vi['duration'] * cfg.video.sample_fps)} frames will be analysed.")

    st.markdown("##### 2 · Options")
    o1, o2, o3 = st.columns([3, 2, 2])
    name = o1.text_input("Session name", value=f"Session {time.strftime('%Y-%m-%d %H:%M')}")
    limit = o2.number_input("Only first N seconds (0 = all)", 0, 100000, 0)
    annotate = o3.checkbox("Create annotated video", value=True, help="Adds name labels on the video. Takes a little extra time.")
    st.markdown("##### 3 · Start")
    if st.button("▶ Start attendance", type="primary", disabled=video is None):
        start_job(video, name.strip() or "Untitled", annotate, int(limit))
        st.rerun()
    if video is None:
        st.caption("Choose a video above to enable the button.")
    with st.expander("What happens when I press Start?"):
        st.markdown("""
1. **Detect**: every sampled frame is searched for faces (RetinaFace on GPU, YuNet on CPU).
2. **Quality check**: faces that are tiny, blurred or turned away are ignored so they cannot cause a wrong match.
3. **Track**: each person is followed across frames, so one person walking through gives one identity.
4. **Recognise**: the best frames of each person are compared with the enrolled photos.
5. **Decide**: a clear match is marked present, an unsure one goes to *review*, and a stranger stays *unknown*.
        """)


# ================================================================================ Sessions & reports
def show_session(sid: int, key: str = "s") -> None:
    roster, unk, info = session_tables(cfg, sid)
    n_present, n_review = int((roster.status == "PRESENT").sum()), int((roster.status == "REVIEW").sum())
    n_abs, n_unk = int((roster.status == "ABSENT").sum()), (int(unk.cluster.nunique()) if len(unk) else 0)
    c = st.columns(4)
    c[0].markdown(stat("Present", n_present, "green"), unsafe_allow_html=True)
    c[1].markdown(stat("Needs review", n_review, "amber"), unsafe_allow_html=True)
    c[2].markdown(stat("Absent", n_abs), unsafe_allow_html=True)
    c[3].markdown(stat("Unknown faces", n_unk, "red"), unsafe_allow_html=True)
    st.write("")
    t_roster, t_faces, t_review, t_unk, t_dl = st.tabs(
        ["📋 Roster", "🖼️ Who was seen", f"⚠️ Review ({n_review})", f"❓ Unknown ({n_unk})", "⬇️ Downloads"])
    with t_roster:
        show = roster.drop(columns=["evidence", "attendance_id"])
        order = {"PRESENT": 0, "REVIEW": 1, "REJECTED": 2, "ABSENT": 3}
        show = show.sort_values("status", key=lambda s_: s_.map(order), kind="stable")
        st.dataframe(style_status(show), width="stretch", hide_index=True, height=min(80 + 35 * len(show), 520))
    with t_faces:
        seen = roster[roster.status == "PRESENT"]
        if seen.empty:
            st.info("Nobody was marked present in this session.")
        cols = st.columns(5)
        for i, (_, r) in enumerate(seen.iterrows()):
            with cols[i % 5], st.container(border=True):
                if r["evidence"] and Path(r["evidence"]).exists():
                    st.image(r["evidence"], width="stretch")
                st.markdown(f"**{r['name']}**")
                st.caption(f"{r['external_id']} · {r['first_seen_s']}s to {r['last_seen_s']}s · match {r['confidence']}")
    with t_review:
        rev = roster[roster.status == "REVIEW"]
        if rev.empty:
            st.success("Nothing to review. Every match was clear.")
        else:
            st.caption("The system is not sure enough to mark these people automatically. Compare the face with the enrolled photos.")
        for _, r in rev.iterrows():
            a, b, c3 = st.columns([1, 3, 2])
            if r["evidence"] and Path(r["evidence"]).exists():
                a.image(r["evidence"], width=140)
            b.markdown(f"**{r['name']}** ({r['external_id']})  \nconfidence {r['confidence']} · seen {r['first_seen_s']}s to {r['last_seen_s']}s")
            if c3.button("✅ Confirm present", key=f"{key}c{r['attendance_id']}"):
                with db.connect(cfg) as s:
                    db.set_attendance_status(s, int(r["attendance_id"]), db.PRESENT)
                    s.commit()
                st.rerun()
            if c3.button("❌ Not this person", key=f"{key}r{r['attendance_id']}"):
                with db.connect(cfg) as s:
                    db.set_attendance_status(s, int(r["attendance_id"]), db.REJECTED)
                    s.commit()
                st.rerun()
    with t_unk:
        if unk.empty:
            st.success("No unknown faces were found.")
        else:
            st.caption("Faces of people who are not in the database. Each picture is one distinct person.")
        cols = st.columns(6)
        for i, (_, u) in enumerate(unk.drop_duplicates("cluster").iterrows()):
            with cols[i % 6]:
                if u["evidence"] and Path(u["evidence"]).exists():
                    st.image(u["evidence"], width="stretch")
                st.caption(f"person #{u['cluster']} · first seen {u['first_seen_s']}s")
    with t_dl:
        d1, d2, d3 = st.columns(3)
        for col, fmt, mime in ((d1, "csv", "text/csv"), (d2, "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")):
            p = export_report(cfg, sid, fmt)
            col.download_button(f"Download {fmt.upper()}", p.read_bytes(), file_name=p.name, mime=mime, key=f"{key}dl{fmt}", width="stretch")
        ann = Path(cfg.paths.data_dir) / "sessions" / str(sid) / "annotated.mp4"
        if ann.exists():
            d3.download_button("Download annotated video", ann.read_bytes(), file_name=ann.name, mime="video/mp4", key=f"{key}dlv", width="stretch")
            st.markdown("**Annotated video** (names drawn on every person)")
            st.video(str(ann))
        else:
            d3.caption("No annotated video for this session.")
    with st.expander("Technical details"):
        st.json(info)


def page_sessions() -> None:
    hero("Sessions & Reports", "Every past run, with its roster, evidence photos and downloadable reports.")
    with db.connect(cfg) as s:
        runs = [(r.id, f"#{r.id}  ·  {r.name}  ·  {r.status}  ·  {r.started_at:%Y-%m-%d %H:%M}") for r in db.list_sessions(s)]
    if not runs:
        st.info("No sessions yet. Run attendance on a video first.")
        return
    ids = [r[0] for r in runs]
    default = ids.index(st.session_state["last_session"]) if st.session_state.get("last_session") in ids else 0
    sid = st.selectbox("Session", ids, index=default, format_func=dict(runs).get)
    show_session(sid)


if page.endswith("People"):
    page_people()
elif page.endswith("Run Attendance"):
    page_run()
else:
    page_sessions()
