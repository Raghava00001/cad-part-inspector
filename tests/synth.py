"""Tiny synthetic 'CAD render + mask + json + photo' generator for fast tests.

Scene: a box face carrying four hex bolts. The render uses flat false colours
(like TestCase2); the 'photo' uses different colours, texture, a small
camera shift and spun bolt heads - i.e. it does not look like the render.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

H, W = 480, 640
BOLTS = {2: (180, 150), 3: (460, 150), 4: (180, 350), 5: (460, 350)}
R_HEX = 30
SHIFT = (7, 5)  # camera shift of the photo vs the render


def hexagon(c: tuple[float, float], r: float, rot_deg: float = 0.0) -> np.ndarray:
    a = np.deg2rad(rot_deg + np.arange(6) * 60 + 30)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1).round().astype(np.int32)


def make_cad() -> tuple[np.ndarray, np.ndarray]:
    cad = np.zeros((H, W, 3), np.uint8)
    mask = np.zeros((H, W, 3), np.uint8)
    cv2.rectangle(cad, (100, 80), (540, 420), (140, 90, 40), -1)
    cv2.rectangle(mask, (100, 80), (540, 420), (0, 0, 1), -1)
    for v, c in BOLTS.items():
        poly = hexagon(c, R_HEX)
        cv2.fillPoly(cad, [poly], (30, 190, 220))
        cv2.circle(cad, c, int(R_HEX * 0.8), (20, 150, 180), 2)
        cv2.fillPoly(mask, [poly], (0, 0, v))
    return cad, mask


def make_photo(
    missing: tuple[int, ...] = (),
    holes: tuple[int, ...] = (),
    spin: float = 12.0,
    seed: int = 0,
    moved: dict[int, tuple[int, int]] | None = None,
    scaled: dict[int, float] | None = None,
) -> np.ndarray:
    """``moved``: bolt stencil -> extra (dx, dy) px; ``scaled``: bolt stencil -> size factor."""
    moved, scaled = moved or {}, scaled or {}
    rs = np.random.RandomState(seed)
    img = rs.randint(150, 230, (H // 8, W // 8, 3)).astype(np.uint8)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)  # blotchy background
    dx, dy = SHIFT
    cv2.rectangle(img, (100 + dx, 80 + dy), (540 + dx, 420 + dy), (105, 108, 110), -1)
    img = np.clip(img.astype(np.int16) + rs.randint(-6, 7, img.shape), 0, 255).astype(np.uint8)
    for i, (v, (x, y)) in enumerate(BOLTS.items()):
        mx, my = moved.get(v, (0, 0))
        c = (x + dx + mx, y + dy + my)
        if v in missing:
            continue
        if v in holes:
            cv2.circle(img, c, int(R_HEX * 0.55), (55, 55, 58), -1)
            cv2.circle(img, c, int(R_HEX * 0.55), (35, 35, 35), 2)
            continue
        poly = hexagon(c, R_HEX * 1.03 * scaled.get(v, 1.0), spin + 7 * i)
        cv2.fillPoly(img, [poly + 3], (60, 60, 60))  # shadow
        cv2.fillPoly(img, [poly], (200, 202, 205))
        cv2.polylines(img, [poly], True, (150, 150, 155), 2)
        cv2.circle(img, c, int(R_HEX * 0.75 * scaled.get(v, 1.0)), (175, 176, 180), 1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _imwrite(path: Path, img: np.ndarray) -> None:
    """cv2.imwrite silently fails on non-ASCII Windows paths -> encode + write bytes."""
    ok, buf = cv2.imencode(path.suffix, img)
    assert ok
    path.write_bytes(buf.tobytes())


def write_case(d: Path, photo: np.ndarray | None = None, parts: list[dict] | None = None, **photo_kw: object) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    cad, mask = make_cad()
    _imwrite(d / "FG_00.png", cad)
    _imwrite(d / "Mask_00_00.bmp", mask)
    _imwrite(d / "BG_00.png", make_photo(**photo_kw) if photo is None else photo)  # type: ignore[arg-type]
    if parts is None:
        parts = [{"NodeId": 0, "Name": "box", "StencilValue": 1}]
        parts += [{"NodeId": 0, "Name": f"bolt_{v - 1}", "StencilValue": v} for v in BOLTS]
        parts += [{"NodeId": 0, "Name": "hidden_nut", "StencilValue": 9}]
    (d / "0000.json").write_text(json.dumps({"Mask_00_00.bmp": parts}))
    return d
