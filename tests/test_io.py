"""Input validation: every bad input must raise InputError with a useful message."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from partcheck.io import InputError, discover_case, load_parts_json, read_image, stencil_from_mask
from tests.synth import write_case


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="not found"):
        read_image(tmp_path / "nope.png")


def test_empty_file(tmp_path: Path) -> None:
    f = tmp_path / "a.png"
    f.write_bytes(b"")
    with pytest.raises(InputError, match="empty"):
        read_image(f)


def test_corrupt_image(tmp_path: Path) -> None:
    f = tmp_path / "a.png"
    f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 50)
    with pytest.raises(InputError, match="could not be decoded"):
        read_image(f)


def test_text_file_with_image_extension(tmp_path: Path) -> None:
    f = tmp_path / "a.jpg"
    f.write_text("hello")
    with pytest.raises(InputError, match="could not be decoded"):
        read_image(f)


def test_wrong_extension(tmp_path: Path) -> None:
    f = tmp_path / "a.gif"
    f.write_bytes(b"GIF89a....")
    with pytest.raises(InputError, match="unsupported extension"):
        read_image(f)


def test_too_small(tmp_path: Path) -> None:
    f = tmp_path / "a.png"
    cv2.imwrite(str(f), np.zeros((20, 20, 3), np.uint8))
    with pytest.raises(InputError, match="too small"):
        read_image(f)


def test_too_large_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import partcheck.io as io

    f = tmp_path / "a.png"
    cv2.imwrite(str(f), np.zeros((100, 100, 3), np.uint8))
    monkeypatch.setattr(io, "MAX_FILE_BYTES", 10)
    with pytest.raises(InputError, match="too large"):
        read_image(f)


def test_too_many_pixels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import partcheck.io as io

    f = tmp_path / "a.png"
    cv2.imwrite(str(f), np.zeros((100, 100, 3), np.uint8))
    monkeypatch.setattr(io, "MAX_PIXELS", 5000)
    with pytest.raises(InputError, match="MP"):
        read_image(f)


def test_16bit_and_alpha_are_normalised(tmp_path: Path) -> None:
    f = tmp_path / "a.png"
    cv2.imwrite(str(f), np.full((80, 80, 4), 40000, np.uint16))
    img = read_image(f)
    assert img.dtype == np.uint8 and img.shape == (80, 80, 3)


def test_unicode_path(tmp_path: Path) -> None:
    d = tmp_path / "ünïcode_ケース"
    d.mkdir()
    f = d / "a.png"
    ok, buf = cv2.imencode(".png", np.full((80, 80, 3), 7, np.uint8))
    f.write_bytes(buf.tobytes())
    assert read_image(f).shape == (80, 80, 3)


def test_stencil_channel_autodetect() -> None:
    m = np.zeros((10, 10, 3), np.uint8)
    m[2:5, 2:5, 2] = 3
    m[6:8, 6:8, 2] = 4
    assert stencil_from_mask(m)[3, 3] == 3
    assert stencil_from_mask(m[..., 2])[7, 7] == 4


@pytest.mark.parametrize(
    "content, msg",
    [
        ("{not json", "not valid JSON"),
        (json.dumps({"m": []}), "no parts"),
        (json.dumps({"m": [{"Name": "a"}]}), "needs 'Name' and 'StencilValue'"),
        (json.dumps({"m": [{"Name": "a", "StencilValue": "2"}]}), "non-integer"),
        (json.dumps({"m": [{"Name": "a", "StencilValue": 300}]}), "outside 1..255"),
        (json.dumps({"m": [{"Name": "a", "StencilValue": 2}, {"Name": "b", "StencilValue": 2}]}), "used by both"),
        (json.dumps({"a": [], "b": []}), "exactly one list"),
        (json.dumps(5), "object or a list"),
    ],
)
def test_bad_json(tmp_path: Path, content: str, msg: str) -> None:
    f = tmp_path / "p.json"
    f.write_text(content)
    with pytest.raises(InputError, match=msg):
        load_parts_json(f)


def test_json_with_bom_and_plain_list(tmp_path: Path) -> None:
    f = tmp_path / "p.json"
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps([{"Name": "a", "StencilValue": 2}]).encode())
    parts, key = load_parts_json(f)
    assert parts[0].stencil == 2 and key is None


def test_discover_both_naming_schemes(tmp_path: Path) -> None:
    write_case(tmp_path / "a")
    ci = discover_case(tmp_path / "a")
    assert ci.cad_path.name == "FG_00.png" and ci.real_paths[0].name == "BG_00.png"
    b = tmp_path / "b"
    b.mkdir()
    for src, dst in (
        ("FG_00.png", "x_CAD.png"),
        ("Mask_00_00.bmp", "x_Mask.png"),
        ("BG_00.png", "x_Real.jpeg"),
        ("0000.json", "x_PartNamesToPixelMap.json"),
    ):
        (b / dst).write_bytes((tmp_path / "a" / src).read_bytes())
    ci = discover_case(b)
    assert ci.cad_path.name == "x_CAD.png" and ci.real_paths[0].name == "x_Real.jpeg"


def test_discover_missing_mask(tmp_path: Path) -> None:
    d = write_case(tmp_path / "a")
    (d / "Mask_00_00.bmp").unlink()
    with pytest.raises(InputError, match="No mask"):
        discover_case(d)
