"""Turn the raw stencil mask into clean per-part regions.

The renderer's mask is anti-aliased at part borders, so a border pixel between
part A and part B can carry an unrelated id (e.g. a washer id smeared along the
whole box outline). We clean each id with a morphological opening and keep only
connected components that are large enough to be a real visible region.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .io import PartSpec


@dataclass
class PartRegion:
    name: str
    stencil: int
    mask: np.ndarray  # bool, full mask resolution
    area: int  # pixels after cleaning
    raw_area: int  # pixels before cleaning
    bbox: tuple[int, int, int, int]  # x, y, w, h


def _kernel(h: int, w: int) -> np.ndarray:
    k = max(3, int(round(min(h, w) / 600)) | 1)  # 5 px for ~3000 px images
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def min_visible_area(h: int, w: int) -> int:
    """Smallest cleaned area treated as 'visible in the CAD view'."""
    return max(150, int(2e-5 * h * w))


def extract_parts(stencil: np.ndarray, parts: list[PartSpec]) -> tuple[list[PartRegion], list[dict]]:
    """Return (visible regions, info about parts not visible in this view)."""
    h, w = stencil.shape
    kern = _kernel(h, w)
    min_area = min_visible_area(h, w)
    visible: list[PartRegion] = []
    hidden: list[dict] = []
    for p in parts:
        raw = stencil == p.stencil
        raw_area = int(raw.sum())
        if raw_area == 0:
            hidden.append({"name": p.name, "stencil": p.stencil, "raw_pixels": 0})
            continue
        clean = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, kern)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        if not keep.any():
            hidden.append({"name": p.name, "stencil": p.stencil, "raw_pixels": raw_area})
            continue
        m = keep[lab]
        ys, xs = np.nonzero(m)
        x0, y0 = int(xs.min()), int(ys.min())
        bbox = (x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1)
        visible.append(PartRegion(p.name, p.stencil, m, int(m.sum()), raw_area, bbox))
    return visible, hidden


def unknown_stencil_values(stencil: np.ndarray, parts: list[PartSpec]) -> list[int]:
    """Stencil ids that cover a real region but are not in the JSON."""
    known = {p.stencil for p in parts}
    vals, counts = np.unique(stencil, return_counts=True)
    h, w = stencil.shape
    return [
        int(v) for v, c in zip(vals, counts, strict=False) if v != 0 and v not in known and c >= min_visible_area(h, w)
    ]
