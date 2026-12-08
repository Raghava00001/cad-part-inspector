"""Unit tests: mask cleaning, peers, decision rule, alignment."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from partcheck.align import estimate_alignment
from partcheck.decide import ABSENT, PRESENT, UNCERTAIN, decide
from partcheck.features import DESC_LEN, PartFeatures
from partcheck.io import PartSpec
from partcheck.mask import extract_parts, unknown_stencil_values
from partcheck.peers import descriptor_distance, hist_distance, peer_ratios, type_key


# ---------------------------------------------------------------- mask
def test_antialias_specks_are_not_visible_parts() -> None:
    """Regression (bug #1): the renderer smears ids along part borders; a 1-px
    line of id 7 along the box edge must not count as a visible part."""
    st = np.zeros((600, 800), np.uint8)
    st[100:500, 100:700] = 2  # box
    st[100, 100:700] = 7  # 1-px anti-aliasing streak
    st[300:340, 300:340] = 5  # a real small part
    vis, hidden = extract_parts(st, [PartSpec("box", 2), PartSpec("washer", 7), PartSpec("nut", 5), PartSpec("x", 9)])
    names = {v.name for v in vis}
    assert names == {"box", "nut"}
    assert {h["name"] for h in hidden} == {"washer", "x"}
    assert next(h for h in hidden if h["name"] == "washer")["raw_pixels"] == 600


def test_unknown_stencil_values_reported() -> None:
    st = np.zeros((600, 800), np.uint8)
    st[0:100, 0:100] = 42
    assert unknown_stencil_values(st, [PartSpec("a", 1)]) == [42]


# ---------------------------------------------------------------- peers
@pytest.mark.parametrize(
    "name, key",
    [
        ("Bolts_M8_4", "bolts_m8"),
        ("large_washer_5", "large_washer"),
        ("Side cover-1", "side cover"),
        ("hex nut style 1 gradeab_iso-7_BRep_1.019", "hex nut style 1 gradeab_iso-7_brep_1"),
    ],
)
def test_type_key(name: str, key: str) -> None:
    assert type_key(name) == key


def _desc(peak: int) -> np.ndarray:
    d = np.full(DESC_LEN, 0.01, np.float32)
    d[peak] = 1.0
    return d


def test_peer_ratio_flags_the_odd_one() -> None:
    descs = [_desc(3), _desc(3), _desc(3), _desc(12)]
    r = peer_ratios(["b_1", "b_2", "b_3", "b_4"], [100] * 4, [0.9, 0.8, 0.85, 0.5], descs)
    assert all(x is not None for x in r)
    assert r[3] > 3 * max(r[:3])  # type: ignore[operator]


def test_peer_needs_three_similar_sized_members() -> None:
    descs = [_desc(3)] * 3
    assert peer_ratios(["b_1", "b_2", "c_1"], [100] * 3, [0.9] * 3, descs) == [None] * 3
    assert peer_ratios(["b_1", "b_2", "b_3"], [100, 100, 1000], [0.9] * 3, descs) == [None] * 3


def test_descriptor_chroma_is_stable_under_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upgrade 2 regression: grey metal sits at a*/b* ~ 128, exactly on a chroma-bin edge, so
    sensor noise flipped pixels between bins at random. With the median filter before the
    descriptor, the chroma block of a noisy grey surface stays at least 2x closer to the
    clean one than without it (measured: 0.22 vs 0.50)."""
    import partcheck.features as F

    clean = np.zeros((400, 400, 3), np.uint8)
    clean[:] = (126, 128, 131)  # neutral grey with a faint warm tint
    noisy = np.clip(clean + np.random.RandomState(0).normal(0, 12, clean.shape), 0, 255).astype(np.uint8)
    m = np.ones((400, 400), bool)
    a, b = F.DESC_BLOCKS[0], F.DESC_BLOCKS[0] + F.DESC_BLOCKS[1]  # chroma block

    def chroma_change(median: int) -> float:
        monkeypatch.setattr(F, "DESC_MEDIAN", median)
        d0 = F.FeatureExtractor(clean, clean)._appearance(m)
        d1 = F.FeatureExtractor(clean, noisy)._appearance(m)
        return hist_distance(d0[a:b], d1[a:b])

    assert chroma_change(5) < 0.5 * chroma_change(1)


def test_descriptor_distance_bounds() -> None:
    a = _desc(1) / _desc(1).sum()
    assert descriptor_distance(a, a) == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < descriptor_distance(a, _desc(30) / _desc(30).sum()) <= 1.0


# ---------------------------------------------------------------- decision rule
def _f(outline: float, large: bool = False) -> PartFeatures:
    return PartFeatures(outline, 0.5, 0.5, 0, 0, 0, 1, 100, large, 100)


def test_decide_shape_only() -> None:
    assert decide(_f(0.80)).status == PRESENT
    assert decide(_f(0.30)).status == ABSENT
    assert decide(_f(0.52)).status == UNCERTAIN  # between thresholds -> no guess


def test_decide_large_parts_have_lower_shape_threshold() -> None:
    assert decide(_f(0.50, large=False)).status != PRESENT
    assert decide(_f(0.50, large=True)).status == PRESENT


def test_decide_peer_veto() -> None:
    assert decide(_f(0.85), peer_ratio=1.0).status == PRESENT
    d = decide(_f(0.85), peer_ratio=3.0)
    assert d.status == ABSENT and "same-type" in d.reason


def test_decide_unregistered_is_never_confident() -> None:
    """Regression (bug #3): without registration no call may be made."""
    for o in (0.2, 0.9):
        d = decide(_f(o), unregistered=True)
        assert d.status == UNCERTAIN and d.confidence == 0


def test_confidence_range() -> None:
    for o in np.linspace(0, 1, 21):
        d = decide(_f(float(o)), peer_ratio=1.0)
        assert 0 <= d.confidence <= 1
        assert (d.confidence == 0) == (d.status == UNCERTAIN)


# ---------------------------------------------------------------- alignment
def _textured(seed: int = 0) -> np.ndarray:
    rs = np.random.RandomState(seed)
    im = cv2.resize(rs.randint(0, 255, (60, 80, 3)).astype(np.uint8), (800, 600), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(im, (200, 150), (600, 450), (40, 40, 40), 6)
    return im


def test_alignment_recovers_shift() -> None:
    a = _textured()
    M = np.float32([[1, 0, 12], [0, 1, -8]])
    b = cv2.warpAffine(a, M, (800, 600), borderMode=cv2.BORDER_REFLECT)
    al = estimate_alignment(a, b)
    assert al.method.startswith("ecc")
    p = cv2.perspectiveTransform(np.float64([[[400, 300]]]), al.H)[0, 0]
    assert abs(p[0] - 412) < 2 and abs(p[1] - 292) < 2


def test_alignment_falls_back_on_unrelated_image() -> None:
    a = _textured(0)
    b = np.random.RandomState(5).randint(0, 255, a.shape).astype(np.uint8)
    al = estimate_alignment(a, b)
    assert al.method in ("identity", "ecc-affine", "ecc-homography")
    if al.method == "identity":
        assert np.allclose(al.H, np.eye(3))
