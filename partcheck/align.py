"""CAD-render -> real-photo registration.

The CAD render and the photo show the assembly from roughly the same camera,
but not pixel-exactly (main case: ~30 px shift + slight perspective). We estimate
a homography with coarse-to-fine ECC (Enhanced Correlation Coefficient) on
*gradient-magnitude* images: colours differ completely between render and
photo, but edges are where they are in both.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Alignment:
    H: np.ndarray  # 3x3, maps CAD/mask pixel coords -> real-image pixel coords
    score: float  # ECC correlation at the finest level (0..1), -1 if not run
    method: str  # "ecc-homography" | "ecc-affine" | "identity"
    note: str = ""


def gradient_magnitude(img: np.ndarray, blur: float = 1.0) -> np.ndarray:
    """Polarity-free edge-strength map normalised to ~[0, 1] (float32)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    if blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    p = float(np.percentile(mag, 99))
    return np.clip(mag / (p + 1e-6), 0, 1)


def _scale_h(H: np.ndarray, s: float) -> np.ndarray:
    S = np.diag([s, s, 1.0])
    return S @ H @ np.linalg.inv(S)


def _plausible(H: np.ndarray, shape: tuple[int, int]) -> bool:
    """Reject degenerate warps: corners must move < 15% of the image size and
    the area must stay within 0.6x..1.6x."""
    h, w = shape
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64).reshape(-1, 1, 2)
    try:
        wc = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    except cv2.error:
        return False
    if not np.all(np.isfinite(wc)):
        return False
    move = np.abs(wc - c.reshape(-1, 2)).max()
    area = cv2.contourArea(wc.astype(np.float32))
    return move < 0.15 * max(h, w) and 0.6 * h * w < area < 1.6 * h * w


def _cad_level(
    cad: np.ndarray, roi: np.ndarray | None, s: float, cache: dict | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """CAD gradient image and ROI mask at pyramid scale ``s`` (memoised in ``cache``)."""
    key = ("ecc_level", round(s, 6))
    if cache is not None and key in cache:
        return cache[key]
    a = gradient_magnitude(cv2.resize(cad, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    a = cv2.GaussianBlur(a, (0, 0), 2.0)
    m = None
    if roi is not None:
        m = cv2.resize(roi.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
        if m.sum() < 100:
            m = None
    if cache is not None:
        cache[key] = (a, m)
    return a, m


def estimate_alignment(
    cad: np.ndarray, real: np.ndarray, roi: np.ndarray | None = None, cache: dict | None = None
) -> Alignment:
    """Estimate H (CAD -> real). ``cad`` and ``real`` must have the same size.

    ``cache`` (per CAD case) keeps the CAD-side gradient images and ROI masks of each
    pyramid level, so the next photo of the same case reuses them (exact).

    Fallback chain: homography ECC -> affine ECC -> identity. Each result is
    sanity-checked; the caller widens its local search when the method is weak.
    """
    if cad.shape[:2] != real.shape[:2]:
        raise ValueError("estimate_alignment expects equally sized images")
    h, w = cad.shape[:2]
    base = 800.0 / max(h, w)  # coarse level ~800 px on the long side
    levels = [base * 0.5, base, min(1.0, base * 2)]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    notes = []
    for mode, name in ((cv2.MOTION_HOMOGRAPHY, "ecc-homography"), (cv2.MOTION_AFFINE, "ecc-affine")):
        H = np.eye(3)
        cc = -1.0
        try:
            for s in levels:
                a, m = _cad_level(cad, roi, s, cache)
                b = gradient_magnitude(cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
                b = cv2.GaussianBlur(b, (0, 0), 2.0)
                Hs = _scale_h(H, s)
                warp = Hs.astype(np.float32) if mode == cv2.MOTION_HOMOGRAPHY else Hs[:2].astype(np.float32)
                cc, warp = cv2.findTransformECC(a, b, warp, mode, crit, m, 5)
                Hs = warp.astype(np.float64) if mode == cv2.MOTION_HOMOGRAPHY else np.vstack([warp, [0, 0, 1]])
                H = _scale_h(Hs, 1.0 / s)
        except cv2.error as e:
            notes.append(f"{name} did not converge ({str(e).strip().splitlines()[-1][:80]})")
            continue
        if not _plausible(H, (h, w)):
            notes.append(f"{name} gave an implausible warp")
            continue
        if cc < 0.3:
            notes.append(f"{name} correlation too low ({cc:.2f})")
            continue
        return Alignment(H, float(cc), name, "; ".join(notes))
    notes.append("falling back to identity (render assumed pre-registered)")
    return Alignment(np.eye(3), -1.0, "identity", "; ".join(notes))
