"""Input discovery, loading and validation.

Every failure raises :class:`InputError` with a message a user can act on;
nothing in here is allowed to crash with a raw OpenCV/JSON traceback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_FILE_BYTES = 200 * 1024 * 1024  # 200 MB per file
MAX_PIXELS = 60_000_000  # ~60 MP
MIN_SIDE = 64


class InputError(ValueError):
    """Raised for any invalid / unusable input. The message is user-facing."""


@dataclass
class PartSpec:
    name: str
    stencil: int


@dataclass
class CaseInputs:
    cad_path: Path
    mask_path: Path
    json_path: Path
    real_paths: list[Path]
    parts: list[PartSpec]
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Low-level readers
# --------------------------------------------------------------------------- #
def _check_file(path: Path, kind: str) -> None:
    if not path.exists():
        raise InputError(f"{kind} file not found: {path}")
    if not path.is_file():
        raise InputError(f"{kind} path is not a file: {path}")
    size = path.stat().st_size
    if size == 0:
        raise InputError(f"{kind} file is empty (0 bytes): {path}")
    if size > MAX_FILE_BYTES:
        raise InputError(f"{kind} file is too large ({size / 1e6:.0f} MB > {MAX_FILE_BYTES / 1e6:.0f} MB): {path}")


def read_image(path: str | Path, kind: str = "image", grayscale_ok: bool = True) -> np.ndarray:
    """Read an image as uint8 BGR (or 2-D for single-channel files).

    Uses ``np.fromfile`` + ``cv2.imdecode`` so that non-ASCII Windows paths work
    (``cv2.imread`` silently returns ``None`` for those).
    """
    path = Path(path)
    _check_file(path, kind)
    if path.suffix.lower() not in IMAGE_EXTS:
        raise InputError(f"{kind} has unsupported extension '{path.suffix}'. Allowed: {sorted(IMAGE_EXTS)}")
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise InputError(f"{kind} could not be decoded (corrupt or not really an image): {path}")
    if img.dtype != np.uint8:
        # 16-bit PNG/TIFF -> scale to 8 bit
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1.0, float(img.max())))
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError(f"{kind} is too small ({w}x{h}); need at least {MIN_SIDE}px per side: {path}")
    if h * w > MAX_PIXELS:
        raise InputError(f"{kind} is too large ({w}x{h} = {h * w / 1e6:.0f} MP > 60 MP): {path}")
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim == 2 and not grayscale_ok:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def stencil_from_mask(mask_img: np.ndarray) -> np.ndarray:
    """Extract the 2-D stencil (part-id) map from a mask image.

    The sample masks are 24-bit BMPs with the id in the red channel and the
    other channels zero. We do not hard-code the channel: we pick the channel
    with the most distinct non-zero values.
    """
    if mask_img.ndim == 2:
        return mask_img
    counts = [np.unique(mask_img[:, :, c]).size for c in range(mask_img.shape[2])]
    return np.ascontiguousarray(mask_img[:, :, int(np.argmax(counts))])


def load_parts_json(path: str | Path) -> tuple[list[PartSpec], str | None]:
    """Parse the part-name -> stencil-value json.

    Accepted shapes::

        {"<mask file name>": [{"Name": str, "StencilValue": int, ...}, ...]}
        [{"Name": str, "StencilValue": int}, ...]
    """
    path = Path(path)
    _check_file(path, "Parts JSON")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as e:
        raise InputError(f"Parts JSON is not UTF-8 text: {path} ({e})") from e
    except json.JSONDecodeError as e:
        raise InputError(f"Parts JSON is not valid JSON: {path} (line {e.lineno}: {e.msg})") from e

    key: str | None = None
    if isinstance(data, dict):
        lists = [(k, v) for k, v in data.items() if isinstance(v, list)]
        if len(lists) != 1:
            raise InputError(f"Parts JSON must contain exactly one list of parts, found {len(lists)}: {path}")
        key, entries = lists[0]
    elif isinstance(data, list):
        entries = data
    else:
        raise InputError(f"Parts JSON must be an object or a list, got {type(data).__name__}: {path}")

    parts: list[PartSpec] = []
    seen: dict[int, str] = {}
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or "Name" not in e or "StencilValue" not in e:
            raise InputError(f"Parts JSON entry #{i} needs 'Name' and 'StencilValue': {e!r}")
        name, val = e["Name"], e["StencilValue"]
        if isinstance(val, bool) or not isinstance(val, int | float) or int(val) != val:
            raise InputError(f"Parts JSON entry #{i} ('{name}') has non-integer StencilValue {val!r}")
        val = int(val)
        if not 1 <= val <= 255:
            raise InputError(f"Parts JSON entry #{i} ('{name}') StencilValue {val} outside 1..255 (8-bit mask)")
        if val in seen:
            raise InputError(f"Parts JSON: StencilValue {val} used by both '{seen[val]}' and '{name}'")
        seen[val] = str(name)
        parts.append(PartSpec(name=str(name), stencil=val))
    if not parts:
        raise InputError(f"Parts JSON lists no parts: {path}")
    return parts, key


# --------------------------------------------------------------------------- #
# Case discovery
# --------------------------------------------------------------------------- #
def _pick(files: list[Path], prefixes: tuple[str, ...], suffixes: tuple[str, ...]) -> list[Path]:
    out = []
    for f in files:
        stem = f.stem.lower()
        if f.suffix.lower() not in IMAGE_EXTS:
            continue
        if stem.startswith(prefixes) or stem.endswith(suffixes):
            out.append(f)
    return sorted(out)


def discover_case(
    case_dir: str | Path,
    real: list[str | Path] | None = None,
    cad: str | Path | None = None,
    mask: str | Path | None = None,
    parts_json: str | Path | None = None,
) -> CaseInputs:
    """Find the CAD render, mask, json and real photo(s) of a case.

    Supports both naming schemes seen for this task:
    ``FG_00.png / Mask_00_00.bmp / BG_00*.png / 0000.json`` and
    ``<x>_CAD.png / <x>_Mask.png / <x>_Real.jpeg / <x>_PartNamesToPixelMap.json``.
    Explicit paths override discovery.
    """
    d = Path(case_dir)
    if not d.is_dir():
        raise InputError(f"Case folder not found: {d}")
    files = [f for f in d.iterdir() if f.is_file()]
    warnings: list[str] = []

    def one(found: list[Path], kind: str) -> Path:
        if not found:
            raise InputError(f"No {kind} found in {d}. Pass it explicitly (see --help).")
        if len(found) > 1:
            warnings.append(f"Several {kind} candidates, using {found[0].name}: {[f.name for f in found]}")
        return found[0]

    cad_p = Path(cad) if cad else one(_pick(files, ("fg_",), ("_cad",)), "CAD render (FG_*.png / *_CAD.png)")
    mask_p = Path(mask) if mask else one(_pick(files, ("mask",), ("_mask",)), "mask (Mask_*.bmp / *_Mask.png)")
    if parts_json:
        json_p = Path(parts_json)
    else:
        # placement.json holds the placement tolerances (partcheck/placement.py), not part names
        js = sorted(f for f in files if f.suffix.lower() == ".json" and f.name.lower() != "placement.json")
        json_p = one(js, "parts JSON (*.json)")
    if real:
        real_ps = [Path(r) for r in real]
    else:
        real_ps = _pick(files, ("bg_",), ("_real",))
        if not real_ps:
            raise InputError(f"No real photo found in {d} (BG_*.png / *_Real.jpeg).")

    parts, key = load_parts_json(json_p)
    if key is not None and Path(key).stem.lower() != mask_p.stem.lower():
        warnings.append(f"JSON key '{key}' does not match mask file '{mask_p.name}' - assuming it describes this mask.")
    return CaseInputs(cad_p, mask_p, json_p, real_ps, parts, warnings)
