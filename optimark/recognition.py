"""Recognition: gallery search, per-track multi-frame fusion and the open-set ACCEPT / REVIEW / UNKNOWN decision."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sqlalchemy.orm import Session

from . import db
from .core import Cfg

ACCEPT, REVIEW, UNKNOWN, SKIP = "ACCEPT", "REVIEW", "UNKNOWN", "SKIP"


# ============================================================================ gallery
@dataclass
class Gallery:
    """All enrollment templates, stacked. `idx` (people x max_templates) groups template rows by person."""
    people: np.ndarray                 # (P,) person ids
    embs: np.ndarray                   # (n, d) L2-normalised templates
    idx: np.ndarray                    # (P, T) row indices into embs, -1 padded
    top_n: int = 2

    @property
    def empty(self) -> bool:
        return len(self.people) == 0


def build_gallery(pids: np.ndarray, embs: np.ndarray, top_n: int = 2) -> Gallery:
    if len(pids) == 0:
        return Gallery(np.zeros(0, np.int64), np.zeros((0, 0), np.float32), np.zeros((0, 0), np.int64), top_n)
    people = np.unique(pids)
    rows = [np.flatnonzero(pids == p) for p in people]
    idx = np.full((len(people), max(len(r) for r in rows)), -1, np.int64)
    for i, r in enumerate(rows):
        idx[i, :len(r)] = r
    return Gallery(people, embs.astype(np.float32), idx, top_n)


def load_gallery(s: Session, cfg: Cfg, model_name: str | None = None) -> Gallery:
    """Gallery for the active embedder from the database (active people only)."""
    pids, embs = db.load_templates(s, model_name or cfg.prof.embedder)
    return build_gallery(pids, embs, cfg.match.top_templates)


def person_scores(g: Gallery, q: np.ndarray) -> np.ndarray:
    """Cosine similarity of each query (m,d) to each person (m,P): mean of that person's top-N template sims.
    Using several templates per person is more robust than one averaged template."""
    if g.empty:
        return np.zeros((len(q), 0), np.float32)
    sims = q @ g.embs.T                                    # (m, n)
    padded = np.where(g.idx[None] >= 0, sims[:, g.idx.clip(0)], -np.inf)   # (m, P, T)
    k = min(g.top_n, padded.shape[2])
    top = -np.sort(-padded, axis=2)[:, :, :k]
    top = np.where(np.isfinite(top), top, np.nan)
    return np.nanmean(top, axis=2).astype(np.float32)


# ============================================================================ per-track fusion
@dataclass
class TrackBuffer:
    """Keeps the K best-quality embeddings seen for one tracked person plus bookkeeping for the report."""
    k: int
    embs: list[np.ndarray] = field(default_factory=list)
    quals: list[float] = field(default_factory=list)
    first_t: float = float("inf")
    last_t: float = 0.0
    n_good: int = 0
    best_q: float = -1.0
    best_crop: np.ndarray | None = None

    def add(self, emb: np.ndarray, quality: float, t: float, crop: np.ndarray | None) -> None:
        self.first_t, self.last_t, self.n_good = min(self.first_t, t), max(self.last_t, t), self.n_good + 1
        if quality > self.best_q:
            self.best_q, self.best_crop = quality, crop
        if len(self.embs) < self.k:
            self.embs.append(emb); self.quals.append(quality)
        else:
            j = int(np.argmin(self.quals))
            if quality > self.quals[j]:
                self.embs[j], self.quals[j] = emb, quality

    def touch(self, t: float) -> None:
        """Record that the track was visible at time t even if no good face was embedded."""
        self.first_t, self.last_t = min(self.first_t, t), max(self.last_t, t)

    def fused(self) -> np.ndarray:
        w = np.asarray(self.quals, np.float32)[:, None] + 1e-3
        e = (np.stack(self.embs) * w).sum(0)
        return (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)


# ============================================================================ decision
@dataclass
class Decision:
    status: str                  # ACCEPT | REVIEW | UNKNOWN | SKIP
    person_id: int | None        # best-matching enrolled person (also set for UNKNOWN: the nearest one)
    score: float                 # fused cosine similarity to that person
    runner_up: float             # best score among the other people
    votes: int                   # stored frames whose own best match is that person
    embedding: np.ndarray | None = None   # fused embedding (used to cluster unknowns)


def decide(g: Gallery, buf: TrackBuffer, cfg: Cfg) -> Decision:
    """Open-set decision. A stranger is never forced onto the nearest enrolled person.
       ACCEPT : fused score >= t_accept AND beats the runner-up by `margin` AND >= n_min frames agree
       REVIEW : fused score >= t_review (ambiguous: a human confirms with the evidence crop)
       UNKNOWN: otherwise"""
    m = cfg.match
    if buf.n_good < m.n_min or not buf.embs:
        return Decision(SKIP, None, 0.0, 0.0, 0)
    fused = buf.fused()
    if g.empty:
        return Decision(UNKNOWN, None, 0.0, 0.0, 0, fused)
    sc = person_scores(g, fused[None])[0]
    order = np.argsort(-sc)
    best = int(order[0])
    s1 = float(sc[best])
    s2 = float(sc[order[1]]) if len(order) > 1 else -1.0
    per_frame = person_scores(g, np.stack(buf.embs))
    votes = int(((per_frame.argmax(1) == best) & (per_frame.max(1) >= m.t_review)).sum())
    pid = int(g.people[best])
    if s1 >= m.t_accept and (s1 - s2) >= m.margin and votes >= m.n_min:
        return Decision(ACCEPT, pid, s1, s2, votes, fused)
    if s1 >= m.t_review and votes >= 2:
        return Decision(REVIEW, pid, s1, s2, votes, fused)
    return Decision(UNKNOWN, pid, s1, s2, votes, fused)


# ============================================================================ unknown clustering
def cluster_unknowns(embs: list[np.ndarray], sim_thr: float) -> list[int]:
    """Greedy centroid clustering so the same stranger seen in several tracks shares a cluster id."""
    cents: list[np.ndarray] = []
    counts: list[int] = []
    labels = []
    for e in embs:
        if cents:
            sims = np.stack(cents) @ e
            j = int(sims.argmax())
            if sims[j] >= sim_thr:
                cents[j] = cents[j] * counts[j] + e
                cents[j] /= np.linalg.norm(cents[j]) + 1e-9
                counts[j] += 1
                labels.append(j)
                continue
        cents.append(e.copy()); counts.append(1); labels.append(len(cents) - 1)
    return labels
