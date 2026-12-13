"""Unit tests for gallery search, multi-frame fusion and the open-set decision rules (no models needed)."""
import numpy as np
import pytest

from optimark.core import load_config
from optimark.recognition import (ACCEPT, REVIEW, SKIP, UNKNOWN, TrackBuffer, build_gallery, cluster_unknowns, decide,
                                  person_scores)

D = 32
rng = np.random.default_rng(0)


def unit(v):
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def noisy(c, s=0.05, n=1):
    return unit(c + rng.normal(0, s, (n, D)))


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c.match.update(t_accept=0.6, t_review=0.4, margin=0.1, n_min=3, buffer_k=8)
    return c


@pytest.fixture()
def people():
    return unit(rng.normal(size=(3, D)))   # three well separated identities


@pytest.fixture()
def gal(people):
    pids = np.repeat([10, 20, 30], 4)
    embs = np.concatenate([noisy(c, 0.08, 4) for c in people])
    return build_gallery(pids, embs, top_n=2)


def buf_of(emb_rows, k=8, q=0.8):
    b = TrackBuffer(k)
    for i, e in enumerate(emb_rows):
        b.add(e, q, float(i), None)
    return b


def test_person_scores_pick_correct_person(gal, people):
    sc = person_scores(gal, noisy(people[1], 0.05, 2))
    assert sc.shape == (2, 3)
    assert (sc.argmax(1) == 1).all() and gal.people[1] == 20


def test_person_with_one_template_still_works(people):
    g = build_gallery(np.array([1, 2, 2]), np.stack([people[0], people[1], noisy(people[1])[0]]), top_n=2)
    sc = person_scores(g, people[0][None])
    assert sc[0, 0] == pytest.approx(1.0, abs=1e-5) and np.isfinite(sc).all()


def test_accept_known_person(gal, people, cfg):
    d = decide(gal, buf_of(noisy(people[2], 0.05, 6)), cfg)
    assert d.status == ACCEPT and d.person_id == 30 and d.votes >= 3


def test_stranger_is_unknown_not_forced_to_nearest(gal, cfg):
    stranger = unit(rng.normal(size=(1, D)))[0]
    d = decide(gal, buf_of(noisy(stranger, 0.05, 6)), cfg)
    assert d.status == UNKNOWN


def test_ambiguous_blend_is_not_accepted(gal, people, cfg):
    blend = unit(people[0] + people[1])[0] if people[0].ndim > 1 else unit(people[0] + people[1])
    d = decide(gal, buf_of(noisy(blend, 0.02, 6)), cfg)
    assert d.status in (REVIEW, UNKNOWN)   # margin rule blocks a confident accept between two similar people


def test_too_few_good_frames_is_skipped(gal, people, cfg):
    assert decide(gal, buf_of(noisy(people[0], 0.05, 2)), cfg).status == SKIP


def test_buffer_keeps_best_k_by_quality():
    b = TrackBuffer(3)
    for i, q in enumerate([0.1, 0.9, 0.5, 0.8, 0.2, 0.95]):
        b.add(np.ones(D, np.float32) * i, q, float(i), None)
    assert sorted(b.quals) == [0.8, 0.9, 0.95] and b.n_good == 6 and b.best_q == 0.95
    assert b.first_t == 0 and b.last_t == 5


def test_empty_gallery_gives_unknown(cfg, people):
    g = build_gallery(np.zeros(0, np.int64), np.zeros((0, 0), np.float32))
    assert g.empty and decide(g, buf_of(noisy(people[0], 0.05, 5)), cfg).status == UNKNOWN


def test_cluster_unknowns_groups_same_face(people):
    a1, a2, b1 = noisy(people[0], 0.03)[0], noisy(people[0], 0.03)[0], noisy(people[1], 0.03)[0]
    assert cluster_unknowns([a1, b1, a2], 0.6) == [0, 1, 0]
