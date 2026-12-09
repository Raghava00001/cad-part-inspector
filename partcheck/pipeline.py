"""End-to-end: case inputs -> per-part decisions (+ alignment info)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .align import Alignment, estimate_alignment
from .decide import ABSENT, DEFAULT, PRESENT, UNCERTAIN, Decision, Thresholds, decide
from .features import FeatureExtractor, PartFeatures
from .io import CaseInputs, InputError, read_image, stencil_from_mask
from .mask import PartRegion, extract_parts, unknown_stencil_values
from .peers import peer_ratios
from .placement import Placement, PlacementConfig, assess_placement, load_placement_config


@dataclass
class PartResult:
    region: PartRegion
    features: PartFeatures
    decision: Decision
    peer_ratio: float | None = None
    placement: Placement | None = None  # Problem 2 prototype (PRESENT, compact parts only)

    def as_dict(self) -> dict:
        d = self.decision
        f = self.features
        return {
            "name": self.region.name,
            "stencil": self.region.stencil,
            "status": d.status,
            "confidence": d.confidence,
            "presence_score": d.presence,
            "shape_score": d.shape_score,
            "peer_score": d.peer_score,
            "peer_oddness": None if self.peer_ratio is None else round(self.peer_ratio, 3),
            "reason": d.reason,
            "cad_bbox_xywh": list(self.region.bbox),
            "cad_visible_pixels": self.region.area,
            "offset_px": [round(f.dx, 1), round(f.dy, 1)],
            "offset_rel": round(float(np.hypot(f.dx, f.dy)) / max(f.size_px, 1.0), 3),
            "features": f.as_dict(),
            "placement": None if self.placement is None else self.placement.as_dict(),
        }


@dataclass
class ImageResult:
    real_path: Path
    alignment: Alignment
    parts: list[PartResult]
    not_visible: list[dict]
    runtime_s: float
    warnings: list[str] = field(default_factory=list)
    real_image: np.ndarray | None = field(default=None, repr=False)  # photo at CAD size (for drawing)
    placement_note: str = ""

    def counts(self) -> dict[str, int]:
        c = {PRESENT: 0, ABSENT: 0, UNCERTAIN: 0}
        for p in self.parts:
            c[p.decision.status] += 1
        c["NOT_VISIBLE_IN_CAD_VIEW"] = len(self.not_visible)
        return c

    def as_dict(self) -> dict:
        return {
            "real_image": self.real_path.name,
            "alignment": {
                "method": self.alignment.method,
                "ecc_score": round(self.alignment.score, 4),
                "note": self.alignment.note,
                "H_cad_to_real": np.round(self.alignment.H, 6).tolist(),
            },
            "summary": self.counts(),
            "parts": [p.as_dict() for p in self.parts],
            "not_visible_in_cad_view": self.not_visible,
            "runtime_s": round(self.runtime_s, 2),
            "warnings": self.warnings,
            "placement_check": {
                "note": self.placement_note,
                "counts": self.placement_counts(),
            },
        }

    def placement_counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for p in self.parts:
            if p.placement is not None:
                c[p.placement.status] = c.get(p.placement.status, 0) + 1
        return c


class CaseModel:
    """Everything derived from the CAD side once (render, mask, parts)."""

    def __init__(self, inputs: CaseInputs) -> None:
        self.inputs = inputs
        self.cad = read_image(inputs.cad_path, "CAD render", grayscale_ok=False)
        mask_img = read_image(inputs.mask_path, "Mask")
        if mask_img.shape[:2] != self.cad.shape[:2]:
            raise InputError(
                f"Mask size {mask_img.shape[1]}x{mask_img.shape[0]} does not match CAD render "
                f"{self.cad.shape[1]}x{self.cad.shape[0]} - they must come from the same render."
            )
        self.stencil = stencil_from_mask(mask_img)
        self.warnings = list(inputs.warnings)
        if not (self.stencil > 0).any():
            raise InputError(f"Mask is empty (all zero) - no parts to check: {inputs.mask_path}")
        self.visible, self.hidden = extract_parts(self.stencil, inputs.parts)
        if not self.visible:
            raise InputError(
                "None of the JSON's stencil values appear in the mask - wrong JSON for this mask? "
                f"JSON values: {sorted(p.stencil for p in inputs.parts)[:10]}..."
            )
        unknown = unknown_stencil_values(self.stencil, inputs.parts)
        if unknown:
            self.warnings.append(f"Mask contains stencil values not listed in the JSON: {unknown}")
        k = max(3, self.stencil.shape[0] // 60) | 1
        self.roi = cv2.dilate((self.stencil > 0).astype(np.uint8), np.ones((k, k), np.uint8))
        # Problem 2 prototype: tolerances from placement.json next to the mask (optional)
        self.placement_cfg: PlacementConfig = load_placement_config(inputs.mask_path.parent, self.visible)
        # CAD-only intermediate results, reused for every photo of this case (exact)
        self.cache: dict = {}


def analyse_image(
    model: CaseModel, real_path: Path, thresholds: Thresholds = DEFAULT, check_placement: bool = True
) -> ImageResult:
    t0 = time.perf_counter()
    warnings = list(model.warnings)
    real = read_image(real_path, "Real photo", grayscale_ok=False)
    if float(real.std()) < 2.0:
        raise InputError(f"Real photo is blank (no contrast at all): {real_path}")
    h, w = model.cad.shape[:2]
    if real.shape[:2] != (h, w):
        ar_real = real.shape[1] / real.shape[0]
        if abs(ar_real - w / h) > 0.05 * (w / h):
            warnings.append(f"Photo aspect ratio {ar_real:.3f} differs from CAD {w / h:.3f}; result less reliable.")
        real = cv2.resize(real, (w, h), interpolation=cv2.INTER_AREA)
        warnings.append(f"Photo resized to the CAD render size {w}x{h}.")

    align = estimate_alignment(model.cad, real, model.roi, model.cache)
    weak = align.method != "ecc-homography"
    if weak:
        warnings.append(f"Global alignment fell back to '{align.method}': {align.note}")
    real_aligned = cv2.warpPerspective(
        real, align.H, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    unregistered = align.method == "identity"
    if unregistered:
        warnings.append(
            "Photo could not be registered to the CAD view (different viewpoint, wrong photo, or "
            "heavy clutter) - all parts reported as UNCERTAIN."
        )
    fx = FeatureExtractor(model.cad, real_aligned, model.cache)
    if fx.grey:
        warnings.append("Photo has no colour; the peer check uses its grey-scale thresholds.")
    feats = [fx.compute(r, search_scale=1.6 if weak else 1.0) for r in model.visible]
    ratios = peer_ratios(
        [r.name for r in model.visible],
        [r.area for r in model.visible],
        [f.outline for f in feats],
        [f.descriptor for f in feats],
    )
    parts = [
        PartResult(r, f, decide(f, pr, thresholds, weak, unregistered, fx.grey), pr)
        for r, f, pr in zip(model.visible, feats, ratios, strict=False)
    ]
    note = "not run"
    if check_placement and not unregistered:
        cfg = model.placement_cfg
        placements = assess_placement(fx, model.visible, feats, [p.decision.status for p in parts], cfg)
        for p, pl in zip(parts, placements, strict=True):
            p.placement = pl
        note = (
            f"prototype; {cfg.scale_note}; position tol {cfg.pos_ok:g}/{cfg.pos_bad:g} {cfg.unit}, "
            f"size tol {cfg.size_ok:.0%}/{cfg.size_bad:.0%}"
        )
    return ImageResult(real_path, align, parts, model.hidden, time.perf_counter() - t0, warnings, real, note)
