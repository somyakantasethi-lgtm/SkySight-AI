import numpy as np
import pytest

from src.reid import ColorHistogramEmbedder, IdentityGallery, l2_normalize


def unit(v):
    return l2_normalize(np.array(v, dtype=np.float32))


def test_new_track_creates_identity_and_keeps_it():
    g = IdentityGallery(threshold=0.6, ttl_s=10)
    e = unit([1, 0, 0, 0])
    i1, s1 = g.resolve(1, "person", e, t=0.0, frame_idx=0)
    assert s1 is None
    i1b, s1b = g.resolve(1, "person", e, t=0.033, frame_idx=1)
    assert i1b.id == i1.id and s1b is None
    assert i1.frames == 2 and i1.last_frame == 1
    assert len(g) == 1 and g.total_reid_hits == 0


def test_reidentification_after_track_loss():
    g = IdentityGallery(threshold=0.6, ttl_s=10)
    i1, _ = g.resolve(1, "person", unit([0.9, 0.1, 0.0, 0.0]), t=0.0, frame_idx=0)
    g.release_missing(set())
    assert not i1.is_active
    i2, score = g.resolve(7, "person", unit([0.92, 0.08, 0.0, 0.0]), t=1.0, frame_idx=30)
    assert i2.id == i1.id
    assert score is not None and score >= 0.6
    assert i1.reid_hits == 1 and i1.segments == 2 and g.total_reid_hits == 1
    assert i1.is_active and i1.active_track_id == 7


def test_different_person_gets_new_identity():
    g = IdentityGallery(threshold=0.6, ttl_s=10)
    i1, _ = g.resolve(1, "person", unit([1, 0, 0]), t=0.0)
    g.release_missing(set())
    i2, score = g.resolve(2, "person", unit([0, 1, 0]), t=1.0)
    assert i2.id != i1.id and score is None and g.total_reid_hits == 0


def test_simultaneous_identities_never_merge():
    g = IdentityGallery(threshold=0.3, ttl_s=10)
    i1, _ = g.resolve(1, "person", unit([1, 0, 0]), t=0.0)
    i2, score = g.resolve(2, "person", unit([1, 0, 0]), t=0.0)  # same look, but i1 is still on screen
    assert i2.id != i1.id and score is None


def test_ttl_expiry_prevents_matching():
    g = IdentityGallery(threshold=0.6, ttl_s=5.0)
    i1, _ = g.resolve(1, "person", unit([1, 0, 0]), t=0.0)
    g.release_missing(set())
    i2, score = g.resolve(2, "person", unit([1, 0, 0]), t=10.0)
    assert i2.id != i1.id and score is None


def test_non_reid_class_never_merges():
    g = IdentityGallery(reid_classes=("person",), threshold=0.5)
    i1, _ = g.resolve(1, "car", unit([1, 0, 0]), t=0.0)
    g.release_missing(set())
    i2, score = g.resolve(2, "car", unit([1, 0, 0]), t=1.0)
    assert i2.id != i1.id and i1.prototype is None and score is None


def test_prototype_is_ema_updated():
    g = IdentityGallery(threshold=0.5, ema=0.8)
    i1, _ = g.resolve(1, "person", unit([1, 0]), t=0.0)
    p0 = i1.prototype.copy()
    g.resolve(1, "person", unit([0, 1]), t=0.1)
    expected = l2_normalize(0.8 * p0 + 0.2 * unit([0, 1]))
    assert np.allclose(i1.prototype, expected, atol=1e-5)
    assert np.linalg.norm(i1.prototype) == pytest.approx(1.0, abs=1e-5)


def test_release_missing_only_frees_vanished_tracks():
    g = IdentityGallery(threshold=0.6, ttl_s=10)
    i1, _ = g.resolve(1, "person", unit([1, 0, 0]), t=0.0)
    i2, _ = g.resolve(2, "person", unit([0, 1, 0]), t=0.0)
    g.release_missing({1})
    assert i1.is_active and not i2.is_active
    i2b, score = g.resolve(3, "person", unit([0, 1, 0]), t=0.5)
    assert i2b.id == i2.id and score is not None


def test_color_embedder_shape_and_similarity():
    emb = ColorHistogramEmbedder()
    red = np.zeros((100, 40, 3), np.uint8)
    red[:, :, 2] = 220
    blue = np.zeros((100, 40, 3), np.uint8)
    blue[:, :, 0] = 220
    out = emb.embed([red, red.copy(), blue])
    assert out.shape == (3, emb.dim)
    assert np.linalg.norm(out[0]) == pytest.approx(1.0, abs=1e-4)
    assert float(out[0] @ out[1]) > 0.99
    assert float(out[0] @ out[2]) < 0.2
    empty = emb.embed([])
    assert empty.shape == (0, emb.dim)
