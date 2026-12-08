"""Generate odd / hostile input cases for the bug hunt (see docs/BUG_HUNT.md).

    python scripts/make_hostile_inputs.py <source case dir> <output dir>

Each sub-folder of <output dir> is a complete case folder with one thing broken.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

FILES = ("BG_00.png", "FG_00.png", "Mask_00_00.bmp", "0000.json")


def main(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    bg = cv2.imread(str(src / "BG_00.png"))
    fg = cv2.imread(str(src / "FG_00.png"))

    def mk(name: str, **alt: Callable[[Path, str], object] | str) -> None:
        d = out / name
        d.mkdir(exist_ok=True)
        keys = dict(zip(("real", "cad", "mask", "js"), FILES, strict=False))
        for k, f in keys.items():
            a = alt.get(k)
            if a is None:
                shutil.copy(src / f, d / f)
            elif a == "SKIP":
                continue
            else:
                a(d, f)  # type: ignore[operator]

    w = cv2.imwrite
    mk("missing_mask", mask="SKIP")
    mk("corrupt_real", real=lambda d, f: (d / f).write_bytes(b"\x89PNG\r\n\x1a\nGARBAGE" * 100))
    mk("truncated_real", real=lambda d, f: (d / f).write_bytes((src / f).read_bytes()[:200000]))
    mk("zero_byte_real", real=lambda d, f: (d / f).write_bytes(b""))
    mk("txt_as_png", real=lambda d, f: (d / f).write_text("hello"))
    mk("blank_real", real=lambda d, f: w(str(d / f), np.full_like(bg, 128)))
    mk("noise_real", real=lambda d, f: w(str(d / f), np.random.RandomState(0).randint(0, 255, bg.shape, np.uint8)))
    mk("gray_real", real=lambda d, f: w(str(d / f), cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)))
    mk("real_16bit", real=lambda d, f: w(str(d / f), bg.astype(np.uint16) * 257))
    mk("real_quarter_size", real=lambda d, f: w(str(d / f), cv2.resize(bg, None, fx=0.25, fy=0.25)))
    mk("real_other_aspect", real=lambda d, f: w(str(d / f), bg[:, : bg.shape[1] * 2 // 3]))
    mk("real_tiny", real=lambda d, f: w(str(d / f), bg[:30, :30]))
    mk("real_rot180", real=lambda d, f: w(str(d / f), cv2.rotate(bg, cv2.ROTATE_180)))
    mk("real_is_cad_render", real=lambda d, f: w(str(d / f), fg))
    mk("bad_json", js=lambda d, f: (d / f).write_text("{not json"))
    mk("json_string_value", js=lambda d, f: (d / f).write_text(json.dumps({"m": [{"Name": "a", "StencilValue": "2"}]})))
    mk(
        "json_duplicate_value",
        js=lambda d, f: (d / f).write_text(
            json.dumps({"m": [{"Name": "a", "StencilValue": 2}, {"Name": "b", "StencilValue": 2}]})
        ),
    )
    mk("json_utf8_bom", js=lambda d, f: (d / f).write_bytes(b"\xef\xbb\xbf" + (src / f).read_bytes()))
    mk(
        "json_wrong_parts",
        js=lambda d, f: (d / f).write_text(json.dumps({"m": [{"Name": "ghost", "StencilValue": 200}]})),
    )
    mk("json_empty_list", js=lambda d, f: (d / f).write_text(json.dumps({"m": []})))
    mk("mask_all_zero", mask=lambda d, f: w(str(d / f), np.zeros_like(bg)))
    mk("mask_wrong_size", mask=lambda d, f: w(str(d / f), np.full((100, 100, 3), 2, np.uint8)))
    mk("cad_wrong_file", cad=lambda d, f: w(str(d / f), cv2.resize(bg, (1000, 800))))
    mk("mask_single_channel_png", mask=lambda d, f: w(str(d / "Mask_00_00.png"), cv2.imread(str(src / f))[..., 2]))
    shutil.copytree(src, out / "ünïcode_ケース", dirs_exist_ok=True)
    print(f"made {sum(1 for _ in out.iterdir())} cases in {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
