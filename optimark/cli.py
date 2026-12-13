"""OptiMark command line:  optimark --help"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import db
from .core import ROOT, enforce_offline, load_config, setup_logging, verify_models

app = typer.Typer(add_completion=False, no_args_is_help=True, help="OptiMark: video-based face attendance")
enroll_app = typer.Typer(no_args_is_help=True, help="Add people and photos")
person_app = typer.Typer(no_args_is_help=True, help="Manage enrolled people")
db_app = typer.Typer(no_args_is_help=True, help="Database")
models_app = typer.Typer(no_args_is_help=True, help="Model files")
app.add_typer(enroll_app, name="enroll")
app.add_typer(person_app, name="person")
app.add_typer(db_app, name="db")
app.add_typer(models_app, name="models")
console = Console()


@app.callback()
def main(ctx: typer.Context,
         config: Path = typer.Option(None, "--config", "-c", help="config.yaml path (default: OPTIMARK_CONFIG or repo config)"),
         profile: str = typer.Option(None, "--profile", "-p", help="gpu_accurate | cpu_fast"),
         verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    import logging

    cfg = load_config(config, profile)
    setup_logging(cfg, logging.DEBUG if verbose else logging.INFO)
    enforce_offline(cfg)
    ctx.obj = cfg


def _cfg(ctx: typer.Context):
    return ctx.obj


# ------------------------------------------------------------------ db / models
@db_app.command("init")
def db_init(ctx: typer.Context) -> None:
    """Create the database tables (safe to run again)."""
    db.init_db(_cfg(ctx))
    console.print(f"[green]database ready[/green]: {_cfg(ctx).db_url}")


@models_app.command("verify")
def models_verify(ctx: typer.Context) -> None:
    """Offline readiness check: every model file present with the right sha256."""
    rows = verify_models(_cfg(ctx))
    t = Table("model", "file", "status")
    for k, f, st in rows:
        t.add_row(k, f, f"[green]{st}[/green]" if st == "OK" else f"[red]{st}[/red]")
    console.print(t)
    need = {_cfg(ctx).prof.detector, _cfg(ctx).prof.embedder}
    bad = [k for k, _, st in rows if st != "OK" and k in need]
    if bad:
        console.print(f"[red]models needed by profile '{_cfg(ctx).profile}' are not ready: {bad}[/red]")
        raise typer.Exit(1)


# ------------------------------------------------------------------ enrollment
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@enroll_app.command("add")
def enroll_add(ctx: typer.Context, external_id: str = typer.Option(..., help="employee / roll number"),
               name: str = typer.Option(...), images: Path = typer.Option(..., help="photo file or folder"),
               department: str = typer.Option(None), email: str = typer.Option(None), phone: str = typer.Option(None)) -> None:
    """Enroll one person from a photo or a folder of photos."""
    from .pipeline import enroll_person

    files = sorted(p for p in images.glob("*") if p.suffix.lower() in IMG_EXT) if images.is_dir() else [images]
    if not files:
        raise typer.BadParameter(f"no images found in {images}")
    res = enroll_person(_cfg(ctx), external_id, name, files, department, email, phone)
    t = Table("photo", "accepted", "reason", "quality")
    for r in res:
        t.add_row(r["file"], "[green]yes[/green]" if r["accepted"] else "[red]no[/red]", r["reason"], f"{r['quality']:.2f}")
    console.print(t)


@enroll_app.command("bulk")
def enroll_bulk_cmd(ctx: typer.Context, csv: Path = typer.Option(..., help="people.csv: external_id,name,department,email,phone"),
                    images_root: Path = typer.Option(..., help="folder with one sub-folder of photos per external_id")) -> None:
    """Enroll many people from a CSV + a folder tree of photos."""
    from .pipeline import enroll_bulk

    summary = enroll_bulk(_cfg(ctx), csv, images_root)
    t = Table("external_id", "photos", "accepted")
    for k, v in summary.items():
        t.add_row(k, str(v["photos"]), str(v["accepted"]))
    console.print(t)


@app.command()
def reindex(ctx: typer.Context) -> None:
    """Re-embed all stored photos with the active model (after switching models)."""
    from .pipeline import reindex as _reindex

    with Progress(TextColumn("{task.description}"), BarColumn(), TimeElapsedColumn(), console=console) as pg:
        task = pg.add_task("re-embedding", total=1.0)
        res = _reindex(_cfg(ctx), lambda f, m: pg.update(task, completed=f, description=m))
    console.print(res)


# ------------------------------------------------------------------ people
@person_app.command("list")
def person_list(ctx: typer.Context, query: str = typer.Option("")) -> None:
    with db.connect(_cfg(ctx)) as s:
        t = Table("external_id", "name", "department", "active", "photos ok")
        for p in db.list_persons(s, query=query):
            t.add_row(p.external_id, p.full_name, p.department or "", "yes" if p.is_active else "no",
                      f"{sum(i.accepted for i in p.images)}/{len(p.images)}")
        console.print(t)


@person_app.command("show")
def person_show(ctx: typer.Context, external_id: str) -> None:
    with db.connect(_cfg(ctx)) as s:
        p = db.get_person(s, external_id)
        if p is None:
            console.print("[red]not found[/red]"); raise typer.Exit(1)
        console.print(dict(external_id=p.external_id, name=p.full_name, department=p.department, email=p.email,
                           phone=p.phone, active=p.is_active, created=str(p.created_at)))
        t = Table("photo", "accepted", "reason", "quality")
        for i in p.images:
            t.add_row(Path(i.file_path).name, str(i.accepted), i.reject_reason or "", f"{i.quality or 0:.2f}")
        console.print(t)


@person_app.command("deactivate")
def person_deactivate(ctx: typer.Context, external_id: str) -> None:
    with db.connect(_cfg(ctx)) as s:
        ok = db.set_active(s, external_id, False); s.commit()
    console.print("deactivated" if ok else "[red]not found[/red]")


@person_app.command("activate")
def person_activate(ctx: typer.Context, external_id: str) -> None:
    with db.connect(_cfg(ctx)) as s:
        ok = db.set_active(s, external_id, True); s.commit()
    console.print("activated" if ok else "[red]not found[/red]")


@person_app.command("delete")
def person_delete(ctx: typer.Context, external_id: str, yes: bool = typer.Option(False, "--yes")) -> None:
    """Permanently delete a person, their photos records and templates."""
    if not yes and not typer.confirm(f"Delete {external_id} and all their data?"):
        raise typer.Abort()
    with db.connect(_cfg(ctx)) as s:
        ok = db.delete_person(s, external_id); s.commit()
    console.print("deleted" if ok else "[red]not found[/red]")


# ------------------------------------------------------------------ attendance
@app.command()
def run(ctx: typer.Context, video: Path = typer.Option(..., exists=True, dir_okay=False),
        session: str = typer.Option(..., help="session name, e.g. 'Class A 2026-12-13'"),
        annotate: bool = typer.Option(False, help="also write an annotated video"),
        max_seconds: float = typer.Option(None, help="only process the first N seconds (quick tests)")) -> None:
    """Mark attendance from a video file."""
    from .pipeline import export_report, run_attendance

    cfg = _cfg(ctx)
    with Progress(TextColumn("{task.description}"), BarColumn(), TimeElapsedColumn(), console=console) as pg:
        task = pg.add_task("starting", total=1.0)
        res = run_attendance(cfg, video, session, annotate, lambda f, m: pg.update(task, completed=f, description=m), max_seconds)
    console.print(f"[green]session {res['session_id']} finished[/green]  {res['elapsed_s']}s for {res['video_s']}s of video "
                  f"({res['realtime_x']}x real time, {res['provider']})")
    _print_session(cfg, res["session_id"])
    console.print(f"report: {export_report(cfg, res['session_id'], 'xlsx')}")


def _print_session(cfg, sid: int) -> None:
    from .pipeline import session_tables

    roster, unk, _ = session_tables(cfg, sid)
    t = Table("external_id", "name", "status", "first seen (s)", "last seen (s)", "confidence")
    colors = {"PRESENT": "green", "REVIEW": "yellow", "ABSENT": "dim"}
    for _, r in roster.iterrows():
        c = colors.get(r["status"], "white")
        t.add_row(r["external_id"], r["name"], f"[{c}]{r['status']}[/{c}]", str(r["first_seen_s"] or ""),
                  str(r["last_seen_s"] or ""), str(r["confidence"] or ""))
    console.print(t)
    console.print(f"present: {(roster.status == 'PRESENT').sum()}  review: {(roster.status == 'REVIEW').sum()}  "
                  f"absent: {(roster.status == 'ABSENT').sum()}  unknown faces: {unk.cluster.nunique() if len(unk) else 0}")


@app.command()
def report(ctx: typer.Context, session: int = typer.Option(...), fmt: str = typer.Option("xlsx", "--format"),
           out: Path = typer.Option(None)) -> None:
    """Export a session to CSV or XLSX."""
    from .pipeline import export_report

    console.print(export_report(_cfg(ctx), session, fmt, out))


@app.command()
def review(ctx: typer.Context, session: int = typer.Option(...), confirm: int = typer.Option(None, help="attendance id to mark PRESENT"),
           reject: int = typer.Option(None, help="attendance id to mark REJECTED")) -> None:
    """List REVIEW / UNKNOWN items of a session, or confirm / reject one."""
    from .pipeline import session_tables

    cfg = _cfg(ctx)
    if confirm or reject:
        with db.connect(cfg) as s:
            db.set_attendance_status(s, confirm or reject, db.PRESENT if confirm else db.REJECTED); s.commit()
    roster, unk, _ = session_tables(cfg, session)
    r = roster[roster.status == "REVIEW"]
    console.print(r[["attendance_id", "external_id", "name", "confidence", "evidence"]].to_string(index=False) if len(r) else "no REVIEW items")
    console.print(unk.to_string(index=False) if len(unk) else "no unknown faces")


@app.command("eval")
def eval_cmd(ctx: typer.Context, manifest: Path = typer.Option(None, help="tests.json from prepare-chokepoint"),
             apply: bool = typer.Option(False, help="write calibrated thresholds into config.yaml")) -> None:
    """Evaluate on ChokePoint, calibrate thresholds on dev videos and report on held-out test videos."""
    from .evaluate import run_eval

    cfg = _cfg(ctx)
    manifest = manifest or Path(cfg.paths.data_dir) / "chokepoint" / "tests.json"
    console.print(f"[green]report written:[/green] {run_eval(cfg, manifest, apply, console.print)}")


@app.command()
def purge(ctx: typer.Context, all_evidence: bool = typer.Option(False, "--all", help="remove all evidence, not only expired")) -> None:
    """Delete stored evidence crops (privacy retention)."""
    from .pipeline import purge as _purge

    console.print(f"removed {_purge(_cfg(ctx), all_evidence)} evidence files")


@app.command()
def ui(ctx: typer.Context, port: int = typer.Option(8501)) -> None:
    """Launch the local web UI (works offline)."""
    cfg = _cfg(ctx)
    env = {**os.environ, "OPTIMARK_CONFIG": str(Path(cfg.root) / "config.yaml"), "OPTIMARK_PROFILE": cfg.profile,
           "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "optimark" / "ui.py"),
                                      "--server.port", str(port), "--server.address", "127.0.0.1",
                                      "--browser.gatherUsageStats", "false"], env=env, cwd=cfg.root))


if __name__ == "__main__":
    app()
