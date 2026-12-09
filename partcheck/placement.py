"""Problem 2 prototype: is a PRESENT part at the right place and of the right size?

For every PRESENT, compact part the feature extractor refines the local pose of
the CAD outline in the (globally registered) photo: shift (sub-pixel) and scale.

    residual   = |shift - expected shift|, where the expected shift is a robust
                 (least-median-of-squares) affine fit of shift vs. part position over all checked
                 parts: it removes the smooth misregistration the global
                 homography left over, so one moved part stands out
    size_dev   = |scale / median scale - 1|

Tolerances come from ``placement.json`` in the case folder (defaults below).
Position tolerances are in mm when a scale reference is given (a part with a
known real dimension, e.g. an M8 hex head = 13 mm across flats), else in px.

    size_dev >= size_bad                        -> WRONG_SIZE
    residual >= pos_bad                         -> MISPLACED
    residual <= pos_ok and size_dev <= size_ok  -> OK
    otherwise                                   -> UNCERTAIN

Limits (also in the README): a single homography cannot separate a misplaced
part from parallax of a part at a different depth; the tolerances were chosen
by looking at the provided photos (one displaced example); scale is only as
good as the 2 % search step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .decide import PRESENT
from .features import FeatureExtractor, PartFeatures
from .io import InputError
from .mask import PartRegion

OK, MISPLACED, WRONG_SIZE = "OK", "MISPLACED", "WRONG_SIZE"
PLACEMENT_UNCERTAIN = "UNCERTAIN"
MIN_PARTS_FOR_MEDIAN = 3
MIN_PARTS_FOR_AFFINE = 6
RANSAC_PX = 12.0  # minimum inlier band of the misregistration fit (full-res px)


@dataclass(frozen=True)
class PlacementConfig:
    pos_ok: float = 15.0  # residual shift at/below which position is OK (unit below)
    pos_bad: float = 18.0  # ...at/above which the part is MISPLACED
    size_ok: float = 0.15  # relative size deviation at/below which size is OK
    size_bad: float = 0.30  # ...at/above which the part is WRONG_SIZE
    unit: str = "px"  # "px" or "mm"
    mm_per_px: float | None = None
    scale_note: str = "no scale reference: tolerances in px of the CAD frame"


DEFAULT_PLACEMENT = PlacementConfig()


@dataclass
class Placement:
    status: str
    residual_px: float
    residual_mm: float | None
    offset_px: tuple[float, float]  # refined shift from the CAD position (full-res px)
    size_ratio: float  # refined scale / median scale of the photo's checked parts
    ncc: float
    reason: str

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "residual_px": round(self.residual_px, 1),
            "residual_mm": None if self.residual_mm is None else round(self.residual_mm, 2),
            "offset_px": [round(self.offset_px[0], 1), round(self.offset_px[1], 1)],
            "size_ratio": round(self.size_ratio, 3),
            "outline_ncc": round(self.ncc, 3),
            "reason": self.reason,
        }


def across_flats_px(region: PartRegion) -> float:
    """Shorter side of the minimum-area rectangle of the part's CAD footprint."""
    cs, _ = cv2.findContours(region.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    return float(min(w, h))


def load_placement_config(case_dir: Path, visible: list[PartRegion]) -> PlacementConfig:
    """Read ``placement.json`` if the case has one; otherwise the px defaults.

    {"position_tol": [ok, bad], "size_tol": [ok, bad],
     "scale_reference": {"part": "Bolts_M8_4", "across_flats_mm": 13.0}}   # optional
    With a scale reference the position tolerances are in mm.
    """
    p = case_dir / "placement.json"
    if not p.exists():
        return DEFAULT_PLACEMENT
    try:
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        d = DEFAULT_PLACEMENT
        pos_ok, pos_bad = (float(v) for v in cfg.get("position_tol", (d.pos_ok, d.pos_bad)))
        size_ok, size_bad = (float(v) for v in cfg.get("size_tol", (d.size_ok, d.size_bad)))
    except (ValueError, TypeError) as e:
        raise InputError(f"placement.json is malformed: {p} ({e})") from e
    if not (0 <= pos_ok < pos_bad and 0 <= size_ok < size_bad):
        raise InputError(f"placement.json tolerances must satisfy 0 <= ok < bad: {p}")
    ref = cfg.get("scale_reference")
    if not ref:
        return PlacementConfig(pos_ok, pos_bad, size_ok, size_bad)
    region = next((r for r in visible if r.name == ref.get("part")), None)
    if region is None:
        raise InputError(f"placement.json scale_reference part {ref.get('part')!r} is not visible in this CAD view")
    af = across_flats_px(region)
    mm = float(ref.get("across_flats_mm", 0))
    if af <= 0 or mm <= 0:
        raise InputError(f"placement.json scale_reference needs a positive across_flats_mm: {p}")
    return PlacementConfig(
        pos_ok,
        pos_bad,
        size_ok,
        size_bad,
        unit="mm",
        mm_per_px=mm / af,
        scale_note=f"scale from {region.name}: {mm:g} mm across flats = {af:.0f} px -> {mm / af:.4f} mm/px",
    )


def _lstsq_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    X = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return sol.T  # 2x3


def _robust_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Robust affine fit: deterministic least-median-of-squares start, Tukey IRLS refinement.

    Every triple of parts is tried (few parts -> exhaustive is cheap); the model with
    the smallest *median* error is the start (robust to up to ~50 % moved parts).
    OpenCV's RANSAC samples at random, which made residuals change between runs."""
    n = len(src)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    span = float(np.ptp(src)) ** 2
    for i, j, k in combinations(range(n), 3):
        tri = src[[i, j, k]]
        u, v = tri[1] - tri[0], tri[2] - tri[0]
        if abs(u[0] * v[1] - u[1] * v[0]) < 1e-3 * span:
            continue  # (nearly) collinear triple: affine undefined
        A = _lstsq_affine(tri, dst[[i, j, k]])
        err = np.hypot(*(src @ A[:, :2].T + A[:, 2] - dst).T)
        med = float(np.median(err))
        if best is None or med < best[0]:
            best = (med, err, err < max(RANSAC_PX, 2.5 * 1.4826 * med))
    if best is None:
        return None
    # The least-median pick is only a start: two triples can have almost the same median
    # error, and tiny input changes (threaded ECC) flip between them. An iteratively
    # reweighted Tukey fit from that start converges to the same answer from nearby starts.
    A = _lstsq_affine(src[best[2]], dst[best[2]])
    for _ in range(30):
        err = np.hypot(*(src @ A[:, :2].T + A[:, 2] - dst).T)
        c = 4.685 * max(1.4826 * float(np.median(err)), RANSAC_PX / 2.5)
        w = np.where(err < c, (1 - (err / c) ** 2) ** 2, 0.0)
        if int((w > 0).sum()) < max(3, n // 2 + 1):
            return None
        sw = np.sqrt(w)[:, None]
        X = np.hstack([src, np.ones((n, 1))])
        sol, *_ = np.linalg.lstsq(X * sw, dst * sw, rcond=None)
        A_new = sol.T
        if np.abs(A_new - A).max() < 1e-6:
            A = A_new
            break
        A = A_new
    return A


def residual_model(centres: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Expected shift of each part from what the global homography left over.

    With >= MIN_PARTS_FOR_AFFINE parts: a robust (least-median) affine map part-centre
    -> shift, i.e. a smooth misregistration field; a part that moved on its own is
    an outlier. (With fewer, any 3 parts fit an affine exactly, so a moved part
    could hide inside the fit.) With 3..5 parts: their median shift. Fewer: zero.
    """
    n = len(shifts)
    if n >= MIN_PARTS_FOR_AFFINE:
        A = _robust_affine(centres, centres + shifts)
        if A is not None:
            return (centres @ A[:, :2].T + A[:, 2]) - centres
    if n >= MIN_PARTS_FOR_MEDIAN:
        return np.repeat(np.median(shifts, axis=0)[None, :], n, axis=0)
    return np.zeros_like(shifts)


def assess_placement(
    fx: FeatureExtractor,
    regions: list[PartRegion],
    feats: list[PartFeatures],
    statuses: list[str],
    cfg: PlacementConfig = DEFAULT_PLACEMENT,
) -> list[Placement | None]:
    """One Placement per part (None = not checked: not PRESENT, or a large part)."""
    idx = [i for i, (f, s) in enumerate(zip(feats, statuses, strict=True)) if s == PRESENT and not f.large]
    # OpenCV's multi-threaded matchTemplate sums in a varying order; near-tied scores then
    # flip between runs and the fine pose jumps by a scale step. One thread = repeatable.
    n_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        poses = {i: fx.refine_pose(regions[i], feats[i]) for i in idx}
    finally:
        cv2.setNumThreads(n_threads)
    out: list[Placement | None] = [None] * len(regions)
    if not idx:
        return out
    shifts = np.array([[poses[i][0], poses[i][1]] for i in idx])
    scales = np.array([poses[i][2] for i in idx])
    centres = np.array([[r.bbox[0] + r.bbox[2] / 2, r.bbox[1] + r.bbox[3] / 2] for r in (regions[i] for i in idx)])
    expected = residual_model(centres, shifts)
    ref_scale = float(np.median(scales)) if len(idx) >= MIN_PARTS_FOR_MEDIAN else 1.0
    for i in idx:
        dx, dy, sc, ncc = poses[i]
        k = idx.index(i)
        res_px = float(np.hypot(dx - expected[k, 0], dy - expected[k, 1]))
        res_mm = None if cfg.mm_per_px is None else res_px * cfg.mm_per_px
        res = res_mm if cfg.unit == "mm" and res_mm is not None else res_px
        ratio = sc / ref_scale
        size_dev = abs(ratio - 1.0)
        u = cfg.unit
        where = f"off by {res:.1f} {u} (tol {cfg.pos_ok:g}/{cfg.pos_bad:g} {u})"
        size = f"size x{ratio:.2f} (tol +-{cfg.size_ok:.0%}/{cfg.size_bad:.0%})"
        if size_dev >= cfg.size_bad:
            st, why = WRONG_SIZE, f"{size}; {where}"
        elif res >= cfg.pos_bad:
            st, why = MISPLACED, f"{where}; {size}"
        elif res <= cfg.pos_ok and size_dev <= cfg.size_ok:
            st, why = OK, f"{where}; {size}"
        else:
            st, why = PLACEMENT_UNCERTAIN, f"between tolerances: {where}; {size}"
        out[i] = Placement(st, res_px, res_mm, (dx, dy), ratio, ncc, why)
    return out
