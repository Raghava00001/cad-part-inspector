"""Overlays and the one-page report image (what gets submitted as a screenshot)."""

from __future__ import annotations

import cv2
import numpy as np

from .decide import ABSENT, PRESENT, UNCERTAIN
from .pipeline import CaseModel, ImageResult, PartResult

COLORS = {PRESENT: (60, 200, 60), ABSENT: (40, 40, 235), UNCERTAIN: (0, 170, 255)}  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _contours(mask: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(cs)


def _to_real(cs: list[np.ndarray], H: np.ndarray, dx: float, dy: float) -> list[np.ndarray]:
    out = []
    for c in cs:
        pts = c.reshape(-1, 1, 2).astype(np.float64) + np.array([dx, dy])
        out.append(cv2.perspectiveTransform(pts, H).round().astype(np.int32))
    return out


def _draw_parts(img: np.ndarray, items: list[tuple[int, PartResult, list[np.ndarray]]], lw: int) -> np.ndarray:
    # big parts first so that small ones stay visible on top
    ordered = sorted(items, key=lambda t: -t[1].region.area)
    fill = img.copy()
    big = 0.03 * img.shape[0] * img.shape[1]
    for _, pr, cs in ordered:
        if pr.region.area < big:  # large parts get an outline only, so small ones stay readable
            cv2.drawContours(fill, cs, -1, COLORS[pr.decision.status], -1)
    out = cv2.addWeighted(fill, 0.35, img, 0.65, 0)
    for _, pr, cs in ordered:
        cv2.drawContours(out, cs, -1, COLORS[pr.decision.status], lw, cv2.LINE_AA)
    fs = max(0.6, img.shape[1] / 2200)
    for idx, pr, cs in items:
        if not cs:
            continue
        allp = np.vstack(cs).reshape(-1, 2)
        x, y = int(allp[:, 0].mean()), int(allp[:, 1].min()) - 6
        label = str(idx)
        (tw, th), _ = cv2.getTextSize(label, FONT, fs, 2)
        x, y = max(0, x - tw // 2), max(th + 2, y)
        cv2.rectangle(out, (x - 3, y - th - 4), (x + tw + 3, y + 4), (255, 255, 255), -1)
        cv2.putText(out, label, (x, y), FONT, fs, COLORS[pr.decision.status], 2, cv2.LINE_AA)
    return out


def overlays(model: CaseModel, res: ImageResult) -> tuple[np.ndarray, np.ndarray]:
    """(CAD render with highlights, photo with highlights), both full resolution."""
    if res.real_image is None:
        raise ValueError("ImageResult has no photo attached")
    lw = max(2, model.cad.shape[1] // 600)
    cad_items, real_items = [], []
    for i, pr in enumerate(res.parts, 1):
        cs = _contours(pr.region.mask)
        cad_items.append((i, pr, cs))
        f = pr.features
        # present -> draw where it was found; absent/uncertain -> where it should be
        dx, dy = (f.dx, f.dy) if pr.decision.status == PRESENT else (0.0, 0.0)
        real_items.append((i, pr, _to_real(cs, res.alignment.H, dx, dy)))
    return _draw_parts(model.cad.copy(), cad_items, lw), _draw_parts(res.real_image.copy(), real_items, lw)


def report(model: CaseModel, res: ImageResult, title: str, width: int = 2000) -> np.ndarray:
    """Side-by-side CAD | photo with numbered highlights + a results table."""
    cad_o, real_o = overlays(model, res)
    half = width // 2
    sc = half / cad_o.shape[1]
    top = np.hstack(
        [
            cv2.resize(cad_o, (half, int(cad_o.shape[0] * sc)), interpolation=cv2.INTER_AREA),
            cv2.resize(real_o, (half, int(real_o.shape[0] * sc)), interpolation=cv2.INTER_AREA),
        ]
    )
    c = res.counts()
    header = np.full((110, width, 3), 255, np.uint8)
    cv2.putText(header, title, (16, 40), FONT, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    summary = (
        f"PRESENT {c[PRESENT]}   ABSENT {c[ABSENT]}   UNCERTAIN {c[UNCERTAIN]}   "
        f"not visible in this CAD view {c['NOT_VISIBLE_IN_CAD_VIEW']}   |   alignment {res.alignment.method} "
        f"(ECC {res.alignment.score:.2f})   |   {res.runtime_s:.1f}s"
    )
    cv2.putText(header, summary, (16, 80), FONT, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(header, "CAD render", (16, 104), FONT, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(header, "Real photo", (half + 16, 104), FONT, 0.6, (120, 120, 120), 1, cv2.LINE_AA)

    rows = [(i, pr) for i, pr in enumerate(res.parts, 1)]
    row_h, cols = 30, 2
    per_col = (len(rows) + cols - 1) // cols
    hidden_lines = _wrap(
        "Not visible in this CAD view (cannot be judged from this viewpoint): "
        + (", ".join(h["name"] for h in res.not_visible) if res.not_visible else "none"),
        width // 9,
    )
    table = np.full((40 + per_col * row_h + 24 * len(hidden_lines) + 60, width, 3), 255, np.uint8)
    for k, (i, pr) in enumerate(rows):
        col, r = divmod(k, per_col)
        x0, y0 = 16 + col * half, 30 + r * row_h
        st = pr.decision.status
        cv2.rectangle(table, (x0, y0 - 18), (x0 + 22, y0 + 4), COLORS[st], -1)
        name = pr.region.name if len(pr.region.name) <= 34 else pr.region.name[:15] + ".." + pr.region.name[-17:]
        conf = f"{pr.decision.confidence:.2f}" if st != UNCERTAIN else " -- "
        cv2.putText(table, f"{i:>2} {name}", (x0 + 30, y0), FONT, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(table, f"{st:<9} {conf}", (x0 + 560, y0), FONT, 0.55, COLORS[st], 2, cv2.LINE_AA)
    y = 40 + per_col * row_h + 6
    for line in hidden_lines:
        cv2.putText(table, line, (16, y), FONT, 0.5, (110, 110, 110), 1, cv2.LINE_AA)
        y += 24
    legend_y = table.shape[0] - 18
    x = 16
    for st, txt in (
        (PRESENT, "present in CAD and photo"),
        (ABSENT, "absent in photo"),
        (UNCERTAIN, "uncertain - review"),
    ):
        cv2.rectangle(table, (x, legend_y - 14), (x + 18, legend_y + 2), COLORS[st], -1)
        cv2.putText(table, txt, (x + 26, legend_y), FONT, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
        x += 360
    return np.vstack([header, top, table])


def _wrap(text: str, n: int) -> list[str]:
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines
