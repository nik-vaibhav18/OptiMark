"""Database: SQLAlchemy tables, engine and plain CRUD functions.

SQLite by default; any SQLAlchemy URL works (PostgreSQL, SQL Server, MySQL) by changing `db_url` in config.yaml
and running `optimark db init`.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, UniqueConstraint,
                        create_engine, delete, event, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from .core import Cfg

log = logging.getLogger("optimark.db")
SCHEMA_VERSION = 1

PRESENT, REVIEW, REJECTED = "PRESENT", "REVIEW", "REJECTED"


class Base(DeclarativeBase):
    pass


class Meta(Base):
    __tablename__ = "meta"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(256))


class Person(Base):
    __tablename__ = "persons"
    id: Mapped[int] = mapped_column(primary_key=True)
    external_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # employee / roll number
    full_name: Mapped[str] = mapped_column(String(200))
    department: Mapped[str | None] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(200))
    phone: Mapped[str | None] = mapped_column(String(40))
    extra: Mapped[dict | None] = mapped_column(JSON)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    images: Mapped[list["EnrollmentImage"]] = relationship(cascade="all, delete-orphan", passive_deletes=True, back_populates="person")
    templates: Mapped[list["FaceTemplate"]] = relationship(cascade="all, delete-orphan", passive_deletes=True, back_populates="person")


class EnrollmentImage(Base):
    __tablename__ = "enrollment_images"
    id: Mapped[int] = mapped_column(primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    file_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    accepted: Mapped[bool] = mapped_column(Boolean, default=False)
    reject_reason: Mapped[str | None] = mapped_column(String(200))
    quality: Mapped[float | None] = mapped_column(Float)
    person: Mapped[Person] = relationship(back_populates="images")


class FaceTemplate(Base):
    __tablename__ = "face_templates"
    id: Mapped[int] = mapped_column(primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("enrollment_images.id", ondelete="CASCADE"))
    model_name: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)  # float32, L2-normalised
    quality: Mapped[float] = mapped_column(Float, default=1.0)
    person: Mapped[Person] = relationship(back_populates="templates")


class SessionRun(Base):
    __tablename__ = "sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    video_path: Mapped[str] = mapped_column(String(500))
    video_sha256: Mapped[str | None] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    profile: Mapped[str] = mapped_column(String(64))
    config_snapshot: Mapped[dict | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="RUNNING")  # RUNNING | DONE | FAILED
    stats: Mapped[dict | None] = mapped_column(JSON)


class Attendance(Base):
    __tablename__ = "attendance"
    __table_args__ = (UniqueConstraint("session_id", "person_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(12))  # PRESENT | REVIEW | REJECTED
    first_seen_s: Mapped[float] = mapped_column(Float)
    last_seen_s: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    n_frames: Mapped[int] = mapped_column(Integer)
    evidence_path: Mapped[str | None] = mapped_column(String(500))
    person: Mapped[Person] = relationship()


class UnknownTrack(Base):
    __tablename__ = "unknown_tracks"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    cluster_id: Mapped[int] = mapped_column(Integer)
    first_seen_s: Mapped[float] = mapped_column(Float)
    n_frames: Mapped[int] = mapped_column(Integer)
    best_sim: Mapped[float | None] = mapped_column(Float)  # similarity to the nearest enrolled person
    evidence_path: Mapped[str | None] = mapped_column(String(500))


# ------------------------------------------------------------------ engine / session
@lru_cache(maxsize=4)
def get_engine(url: str):
    kw = {}
    if url.startswith("sqlite"):
        kw["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url:
            from sqlalchemy.pool import StaticPool

            kw["poolclass"] = StaticPool
    eng = create_engine(url, future=True, **kw)
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _fk(dbapi_con, _):  # enforce foreign keys + cascades in SQLite
            dbapi_con.execute("PRAGMA foreign_keys=ON")
    return eng


def connect(cfg: Cfg) -> Session:
    """Usage: `with connect(cfg) as s: ...` (commit explicitly with s.commit())."""
    return Session(get_engine(cfg.db_url), expire_on_commit=False)


def init_db(cfg: Cfg) -> None:
    if cfg.db_url.startswith("sqlite:///") and ":memory:" not in cfg.db_url:
        Path(cfg.db_url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(get_engine(cfg.db_url))
    with connect(cfg) as s:
        row = s.get(Meta, "schema_version")
        if row is None:
            s.add(Meta(key="schema_version", value=str(SCHEMA_VERSION)))
        elif int(row.value) != SCHEMA_VERSION:
            raise RuntimeError(f"database schema v{row.value}, code expects v{SCHEMA_VERSION}")
        s.commit()


# ------------------------------------------------------------------ persons / enrollment
def add_person(s: Session, external_id: str, full_name: str, department: str | None = None,
               email: str | None = None, phone: str | None = None, extra: dict | None = None) -> Person:
    p = s.scalar(select(Person).where(Person.external_id == external_id))
    if p is None:
        p = Person(external_id=external_id, full_name=full_name)
        s.add(p)
    p.full_name, p.department, p.email, p.phone = full_name, department, email, phone
    p.extra = extra
    s.flush()
    return p


def get_person(s: Session, external_id: str) -> Person | None:
    return s.scalar(select(Person).where(Person.external_id == external_id))


def list_persons(s: Session, active_only: bool = False, query: str = "") -> list[Person]:
    q = select(Person).order_by(Person.external_id)
    if active_only:
        q = q.where(Person.is_active)
    if query:
        like = f"%{query}%"
        q = q.where(Person.full_name.ilike(like) | Person.external_id.ilike(like) | Person.department.ilike(like))
    return list(s.scalars(q))


def set_active(s: Session, external_id: str, active: bool) -> bool:
    p = get_person(s, external_id)
    if p is None:
        return False
    p.is_active = active
    return True


def delete_person(s: Session, external_id: str) -> bool:
    p = get_person(s, external_id)
    if p is None:
        return False
    s.delete(p)
    return True


def add_image(s: Session, person_id: int, file_path: str, sha256: str, accepted: bool,
              reject_reason: str | None, quality: float | None) -> EnrollmentImage:
    img = EnrollmentImage(person_id=person_id, file_path=file_path, sha256=sha256, accepted=accepted,
                          reject_reason=reject_reason, quality=quality)
    s.add(img)
    s.flush()
    return img


def add_template(s: Session, person_id: int, image_id: int, model_name: str, emb: np.ndarray, quality: float) -> None:
    s.add(FaceTemplate(person_id=person_id, image_id=image_id, model_name=model_name,
                       embedding=np.asarray(emb, np.float32).tobytes(), quality=quality))


def clear_templates(s: Session, model_name: str | None = None) -> None:
    q = delete(FaceTemplate)
    if model_name:
        q = q.where(FaceTemplate.model_name == model_name)
    s.execute(q)


def load_templates(s: Session, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """All templates of ACTIVE people for one model -> (person_ids[n], embeddings[n, d])."""
    rows = s.execute(select(FaceTemplate.person_id, FaceTemplate.embedding)
                     .join(Person).where(Person.is_active, FaceTemplate.model_name == model_name)).all()
    if not rows:
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
    return (np.array([r[0] for r in rows], np.int64),
            np.stack([np.frombuffer(r[1], np.float32) for r in rows]))


# ------------------------------------------------------------------ sessions / attendance
def create_session(s: Session, name: str, video_path: str, video_sha256: str | None, profile: str,
                   config_snapshot: dict) -> SessionRun:
    run = SessionRun(name=name, video_path=video_path, video_sha256=video_sha256, profile=profile,
                     config_snapshot=json.loads(json.dumps(config_snapshot, default=str)))
    s.add(run)
    s.flush()
    return run


def finish_session(s: Session, session_id: int, status: str, stats: dict) -> None:
    run = s.get(SessionRun, session_id)
    run.status, run.finished_at, run.stats = status, datetime.now(), json.loads(json.dumps(stats, default=str))


def upsert_attendance(s: Session, session_id: int, person_id: int, status: str, first_seen: float, last_seen: float,
                      confidence: float, n_frames: int, evidence_path: str | None) -> Attendance:
    """One record per (session, person). If several tracks match the same person they are merged."""
    a = s.scalar(select(Attendance).where(Attendance.session_id == session_id, Attendance.person_id == person_id))
    if a is None:
        a = Attendance(session_id=session_id, person_id=person_id, status=status, first_seen_s=first_seen,
                       last_seen_s=last_seen, confidence=confidence, n_frames=n_frames, evidence_path=evidence_path)
        s.add(a)
    else:
        a.first_seen_s, a.last_seen_s = min(a.first_seen_s, first_seen), max(a.last_seen_s, last_seen)
        a.n_frames += n_frames
        if status == PRESENT:
            a.status = PRESENT
        if confidence > a.confidence:
            a.confidence, a.evidence_path = confidence, evidence_path
    s.flush()
    return a


def set_attendance_status(s: Session, attendance_id: int, status: str) -> None:
    s.get(Attendance, attendance_id).status = status


def list_attendance(s: Session, session_id: int) -> list[Attendance]:
    return list(s.scalars(select(Attendance).where(Attendance.session_id == session_id)
                          .order_by(Attendance.first_seen_s)))


def add_unknown(s: Session, session_id: int, cluster_id: int, first_seen: float, n_frames: int,
                best_sim: float | None, evidence_path: str | None) -> None:
    s.add(UnknownTrack(session_id=session_id, cluster_id=cluster_id, first_seen_s=first_seen, n_frames=n_frames,
                       best_sim=best_sim, evidence_path=evidence_path))


def list_unknowns(s: Session, session_id: int) -> list[UnknownTrack]:
    return list(s.scalars(select(UnknownTrack).where(UnknownTrack.session_id == session_id)
                          .order_by(UnknownTrack.cluster_id, UnknownTrack.first_seen_s)))


def list_sessions(s: Session) -> list[SessionRun]:
    return list(s.scalars(select(SessionRun).order_by(SessionRun.id.desc())))


def clear_session_results(s: Session, session_id: int) -> None:
    s.execute(delete(Attendance).where(Attendance.session_id == session_id))
    s.execute(delete(UnknownTrack).where(UnknownTrack.session_id == session_id))


def old_sessions(s: Session, days: int) -> list[SessionRun]:
    cutoff = datetime.now() - timedelta(days=days)
    return list(s.scalars(select(SessionRun).where(SessionRun.started_at < cutoff)))
