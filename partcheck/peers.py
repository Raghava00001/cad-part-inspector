"""Peer consistency: compare a part with other instances of the same part type.

Rationale: the CAD render cannot tell us what a bolt head *looks like* in the
photo (materials and lighting differ, TestCase2 even uses false colours), but
the other bolts of the same type in the *same photo* can. An empty hole, a
painted-over patch or a different object stands out from its siblings.

Procedure for a group of >= 3 same-type parts of similar CAD size:
1. reference set = the ceil(n/2) (at least 2) members whose outline matches
   the CAD best - the most trustworthy "present" examples;
2. spread S = median colour-histogram distance among the references;
3. for each member, D = median distance to the references (excluding itself);
4. oddness ratio R = D / max(S, MIN_SPREAD). R ~ 1 -> looks like its peers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations

import numpy as np

from .features import DESC_BLOCKS

MIN_GROUP = 3
MIN_SPREAD = 0.08  # floor for S so near-identical references don't explode R


def type_key(name: str) -> str:
    """'Bolts_M8_4' -> 'bolts_m8', 'large_washer_5' -> 'large_washer',
    'hex nut ... BRep_1.019' -> 'hex nut ... brep_1'."""
    return re.sub(r"[\s_\-.]*\d+$", "", name.strip().lower())


def hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - Bhattacharyya coefficient of two histograms (normalised here), in [0, 1].
    Two empty histograms are identical (0); one empty vs one non-empty is maximal (1)."""
    a = np.clip(a, 0, None).astype(np.float64)
    b = np.clip(b, 0, None).astype(np.float64)
    sa, sb = a.sum(), b.sum()
    if sa <= 0 or sb <= 0:
        return 0.0 if sa == sb else 1.0
    return float(np.clip(1.0 - np.sum(np.sqrt((a / sa) * (b / sb))), 0.0, 1.0))


def descriptor_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean of the block-wise histogram distances (see features.DESC_BLOCKS)."""
    out, i = [], 0
    for n in DESC_BLOCKS:
        out.append(hist_distance(a[i : i + n], b[i : i + n]))
        i += n
    return float(np.mean(out))


def peer_ratios(
    names: Sequence[str], areas: Sequence[int], outlines: Sequence[float], descriptors: Sequence[np.ndarray | None]
) -> list[float | None]:
    """Oddness ratio R for each part, or None when it has too few peers."""
    n = len(names)
    out: list[float | None] = [None] * n
    keys = [type_key(x) for x in names]
    for i in range(n):
        if descriptors[i] is None:
            continue
        peers = [
            j
            for j in range(n)
            if keys[j] == keys[i] and descriptors[j] is not None and 0.5 <= areas[j] / max(areas[i], 1) <= 2.0
        ]
        if len(peers) < MIN_GROUP:
            continue
        ranked = sorted(peers, key=lambda j: -outlines[j])
        refs = ranked[: max(2, (len(peers) + 1) // 2)]
        pair_d = [descriptor_distance(descriptors[a], descriptors[b]) for a, b in combinations(refs, 2)]  # type: ignore[arg-type]
        spread = max(float(np.median(pair_d)), MIN_SPREAD)
        d = [descriptor_distance(descriptors[i], descriptors[j]) for j in refs if j != i]  # type: ignore[arg-type]
        out[i] = float(np.median(d)) / spread
    return out
