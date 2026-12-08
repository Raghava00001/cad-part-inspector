"""Command-line entry point.

Examples
--------
    python main.py --case data/main                 # every BG_* photo in the folder
    python main.py --case data/testcase2 --out results/testcase2
    python main.py --case data/main --real data/main/BG_00_TestImage.png
    python main.py --all data                       # every case folder under data/
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

from partcheck.io import InputError, discover_case
from partcheck.pipeline import CaseModel, analyse_image
from partcheck.visualize import overlays, report

EXIT_OK, EXIT_UNEXPECTED, EXIT_INPUT = 0, 1, 2


def write_image(path: Path, img: np.ndarray) -> None:
    """cv2.imwrite fails silently on non-ASCII Windows paths -> encode + write bytes."""
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError(f"could not encode {path}")
    path.write_bytes(buf.tobytes())


def run_case(
    case_dir: Path,
    out_dir: Path,
    real: list[str] | None = None,
    cad: str | None = None,
    mask: str | None = None,
    parts_json: str | None = None,
    quiet: bool = False,
) -> dict:
    inputs = discover_case(case_dir, real=real, cad=cad, mask=mask, parts_json=parts_json)
    model = CaseModel(inputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    case_result = {
        "case": case_dir.name,
        "cad": inputs.cad_path.name,
        "mask": inputs.mask_path.name,
        "parts_json": inputs.json_path.name,
        "parts_in_json": len(inputs.parts),
        "parts_visible_in_cad_view": len(model.visible),
        "images": [],
        "warnings": model.warnings,
    }
    for rp in inputs.real_paths:
        res = analyse_image(model, rp)
        stem = rp.stem
        title = f"{case_dir.name} / {rp.name}  -  CAD part presence check"
        write_image(out_dir / f"{stem}_report.png", report(model, res, title))
        cad_o, real_o = overlays(model, res)
        write_image(out_dir / f"{stem}_overlay_real.jpg", real_o)
        write_image(out_dir / f"{stem}_overlay_cad.jpg", cad_o)
        d = res.as_dict()
        (out_dir / f"{stem}_result.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
        case_result["images"].append(d)
        if not quiet:
            _print_result(case_dir.name, res.as_dict())
    (out_dir / "case_summary.json").write_text(json.dumps(case_result, indent=2), encoding="utf-8")
    return case_result


def _print_result(case: str, d: dict) -> None:
    s = d["summary"]
    print(f"\n== {case}/{d['real_image']}  ({d['runtime_s']}s, alignment {d['alignment']['method']})")
    for p in d["parts"]:
        conf = f"{p['confidence']:.2f}" if p["status"] != "UNCERTAIN" else "  - "
        print(f"   {p['status']:<9} {conf}  {p['name']}")
    print(
        f"   -> present {s['PRESENT']}, absent {s['ABSENT']}, uncertain {s['UNCERTAIN']}, "
        f"not visible in CAD view {s['NOT_VISIBLE_IN_CAD_VIEW']}"
    )
    for w in d["warnings"]:
        print(f"   ! {w}")


def _safe_console() -> None:
    """Windows consoles/pipes often use cp1252: printing a non-ASCII file name
    must not crash a run whose results are already written (bug #3)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _safe_console()
    ap = argparse.ArgumentParser(description="Check which CAD parts are present in a real photo.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--case", type=Path, help="case folder (FG_*/Mask_*/BG_*/*.json)")
    g.add_argument("--all", type=Path, help="parent folder: run every case sub-folder")
    ap.add_argument("--real", nargs="+", help="explicit real photo(s)")
    ap.add_argument("--cad", help="explicit CAD render")
    ap.add_argument("--mask", help="explicit mask")
    ap.add_argument("--json", dest="parts_json", help="explicit part-name/pixel-value JSON")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.case:
            run_case(
                a.case,
                a.out if a.out != Path("results") else Path("results") / a.case.name,
                a.real,
                a.cad,
                a.mask,
                a.parts_json,
                a.quiet,
            )
        else:
            if not a.all.is_dir():
                raise InputError(f"Folder not found: {a.all}")
            cases = sorted(d for d in a.all.iterdir() if d.is_dir() and any(d.glob("*.json")))
            if not cases:
                raise InputError(f"No case folders (with a .json) under {a.all}")
            for c in cases:
                run_case(c, a.out / c.name, quiet=a.quiet)
    except InputError as e:
        print(f"INPUT ERROR: {e}", file=sys.stderr)
        return EXIT_INPUT
    except KeyboardInterrupt:
        return 130
    except Exception:  # never a silent crash: report and use a distinct exit code
        traceback.print_exc()
        print("UNEXPECTED ERROR - please report with the traceback above.", file=sys.stderr)
        return EXIT_UNEXPECTED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
