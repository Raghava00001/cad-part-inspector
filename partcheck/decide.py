"""Turn per-part evidence into PRESENT / ABSENT / UNCERTAIN + confidence.

Fuzzy-AND of two cues:

    shape    = clip((outline - lo) / (hi - lo), 0, 1)        # CAD outline found?
    peer_ok  = 1 - clip((R - r_lo) / (r_hi - r_lo), 0, 1)    # looks like its siblings?
    presence = min(shape, peer_ok)    (just ``shape`` when the part has no peers)

    presence >= present_min -> PRESENT
    presence <= absent_max  -> ABSENT
    otherwise               -> UNCERTAIN   (never a forced guess)

Large parts (box, covers) have long outlines that cannot match by chance, so
their shape threshold is lower. The constants were set by inspecting the
provided labelled photos; the README reports results with that caveat.
"""

from __future__ import annotations

from dataclasses import dataclass

from .features import PartFeatures

PRESENT = "PRESENT"
ABSENT = "ABSENT"
UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class Thresholds:
    outline_lo: float = 0.45  # outline NCC at/below which shape evidence is zero
    outline_hi: float = 0.70  # ...at/above which it is full
    outline_lo_large: float = 0.35  # same, for large parts
    peer_lo: float = 1.6  # oddness ratio up to which a part looks like its peers
    peer_hi: float = 2.2  # ...from which it is clearly different
    peer_lo_grey: float = 0.9  # grey-scale photos: no chroma -> peers are closer, scale shrinks
    peer_hi_grey: float = 1.3
    absent_max: float = 0.15
    present_min: float = 0.35


DEFAULT = Thresholds()


@dataclass
class Decision:
    status: str
    confidence: float  # 0.5..1 for PRESENT/ABSENT (distance from the boundary), 0 for UNCERTAIN
    presence: float  # fused presence score 0..1
    shape_score: float
    peer_score: float | None  # None = no same-type peers to compare with
    reason: str


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


def decide(
    f: PartFeatures,
    peer_ratio: float | None = None,
    t: Thresholds = DEFAULT,
    weak_alignment: bool = False,
    unregistered: bool = False,
    grey: bool = False,
) -> Decision:
    """``unregistered``: the photo could not be aligned to the CAD view at all.
    Then neither call is trustworthy (a part may sit elsewhere, an unrelated
    edge may sit where a part should be), so everything is UNCERTAIN."""
    lo = t.outline_lo_large if f.large else t.outline_lo
    shape = _clip01((f.outline - lo) / (t.outline_hi - lo))
    p_lo, p_hi = (t.peer_lo_grey, t.peer_hi_grey) if grey else (t.peer_lo, t.peer_hi)
    peer_ok = None if peer_ratio is None else 1.0 - _clip01((peer_ratio - p_lo) / (p_hi - p_lo))
    presence = shape if peer_ok is None else min(shape, peer_ok)

    if presence >= t.present_min:
        status = PRESENT
        conf = 0.5 + 0.5 * _clip01((presence - t.present_min) / (1.0 - t.present_min))
        reason = f"CAD outline found (NCC {f.outline:.2f})"
        if peer_ok is not None:
            reason += f"; looks like its same-type peers (oddness {peer_ratio:.1f})"
    elif presence <= t.absent_max:
        status = ABSENT
        conf = 0.5 + 0.5 * _clip01((t.absent_max - presence) / t.absent_max)
        if shape <= t.absent_max:
            reason = f"no part-shaped outline at the expected place (NCC {f.outline:.2f})"
        else:
            reason = f"outline-like edges, but appearance differs from same-type parts (oddness {peer_ratio:.1f})"
    else:
        status = UNCERTAIN
        conf = 0.0
        reason = f"evidence between thresholds (presence {presence:.2f}) - needs a human look"

    if unregistered:
        status, conf = UNCERTAIN, 0.0
        reason = "photo could not be registered to the CAD view - no reliable call possible"
    if weak_alignment and status != UNCERTAIN:
        conf *= 0.8
        reason += "; global alignment was weak"
    return Decision(
        status,
        round(conf, 3),
        round(presence, 3),
        round(shape, 3),
        None if peer_ok is None else round(peer_ok, 3),
        reason,
    )
