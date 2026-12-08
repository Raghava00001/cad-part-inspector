"""Pipeline behaviour on synthetic scenes + edge cases + one end-to-end run."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import main as cli
from partcheck.decide import ABSENT, PRESENT, UNCERTAIN
from partcheck.io import InputError, discover_case
from partcheck.pipeline import CaseModel, ImageResult, analyse_image
from tests.conftest import DATA, run_synth, status
from tests.synth import make_photo, write_case


def test_all_present(synth_all_present: ImageResult) -> None:
    st = status(synth_all_present)
    assert st == {"box": PRESENT, "bolt_1": PRESENT, "bolt_2": PRESENT, "bolt_3": PRESENT, "bolt_4": PRESENT}
    assert [h["name"] for h in synth_all_present.not_visible] == ["hidden_nut"]
    assert synth_all_present.alignment.method == "ecc-homography"


def test_missing_bolt_is_absent(synth_missing: ImageResult) -> None:
    st = status(synth_missing)
    assert st["bolt_2"] == ABSENT
    assert all(st[k] == PRESENT for k in ("box", "bolt_1", "bolt_3", "bolt_4"))


def test_empty_hole_is_absent(tmp_path: Path) -> None:
    st = status(run_synth(tmp_path, holes=(4,)))
    assert st["bolt_3"] == ABSENT and st["bolt_1"] == PRESENT


@pytest.mark.parametrize("kind", ["noise", "jpeg"])
def test_empty_hole_not_present_under_noise_or_jpeg(tmp_path: Path, kind: str) -> None:
    """Upgrade 2 robustness check (end to end): a hole stays not-PRESENT under noise / JPEG.
    (The synthetic hole is very distinct, so this also passed before the fix; the mechanism
    itself is pinned by test_units.test_descriptor_chroma_is_stable_under_noise.)"""
    photo = make_photo(holes=(4,))
    if kind == "noise":
        rs = np.random.RandomState(3)
        photo = np.clip(photo + rs.normal(0, 12, photo.shape), 0, 255).astype(np.uint8)
    else:
        photo = cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], cv2.IMREAD_COLOR)
    st = status(run_synth(tmp_path, photo=photo))
    assert st["bolt_3"] != PRESENT
    assert st["bolt_1"] == PRESENT


def test_rotated_part_still_present(tmp_path: Path) -> None:
    """Bolt heads spun by 25-46 deg relative to the CAD must still be found."""
    st = status(run_synth(tmp_path, spin=25.0))
    assert all(v == PRESENT for v in st.values())


def test_partially_occluded_part_is_not_called_absent(tmp_path: Path) -> None:
    photo = make_photo()
    cv2.rectangle(photo, (130, 100), (180, 200), (30, 120, 200), -1)  # covers ~1/2 of bolt_1
    st = status(run_synth(tmp_path, photo=photo))
    assert st["bolt_1"] in (PRESENT, UNCERTAIN)
    assert st["bolt_2"] == PRESENT


def test_blank_photo_rejected(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="blank"):
        run_synth(tmp_path, photo=np.full((480, 640, 3), 128, np.uint8))


def test_wrong_cad_file_rejected(tmp_path: Path) -> None:
    d = write_case(tmp_path)
    cv2.imwrite(str(d / "FG_00.png"), np.zeros((300, 300, 3), np.uint8))
    with pytest.raises(InputError, match="does not match CAD render"):
        CaseModel(discover_case(d))


def test_json_for_another_mask_rejected(tmp_path: Path) -> None:
    d = write_case(tmp_path, parts=[{"Name": "ghost", "StencilValue": 200}])
    with pytest.raises(InputError, match="wrong JSON"):
        CaseModel(discover_case(d))


def test_unregistrable_photo_gives_only_uncertain(tmp_path: Path) -> None:
    """Regression (bug #3): pure noise used to produce confident ABSENT calls."""
    noise = np.random.RandomState(1).randint(0, 255, (480, 640, 3)).astype(np.uint8)
    res = run_synth(tmp_path, photo=noise)
    if res.alignment.method == "identity":
        assert all(s == UNCERTAIN for s in status(res).values())
    else:  # if ECC somehow converged, at least nothing may be a confident PRESENT
        assert PRESENT not in status(res).values()


def test_greyscale_photo_flagged_and_hole_not_called_present(tmp_path: Path) -> None:
    """Regression (bug #2): grey photos made holes look like bolts to the peer check."""
    grey = cv2.cvtColor(cv2.cvtColor(make_photo(holes=(4,)), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    res = run_synth(tmp_path, photo=grey)
    assert any("no colour" in w for w in res.warnings)
    assert status(res)["bolt_3"] != PRESENT


def test_photo_of_different_size_is_resized(tmp_path: Path) -> None:
    small = cv2.resize(make_photo(missing=(5,)), (320, 240))
    res = run_synth(tmp_path, photo=small)
    assert any("resized" in w for w in res.warnings)
    assert status(res)["bolt_4"] in (ABSENT, UNCERTAIN)


# ---------------------------------------------------------------- CLI
def test_cli_input_error_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--case", str(tmp_path / "does_not_exist")]) == cli.EXIT_INPUT
    assert "INPUT ERROR" in capsys.readouterr().err


def test_cli_unicode_case_dir(tmp_path: Path) -> None:
    """Regression (bug #4): printing a non-ASCII path crashed on cp1252 consoles."""
    d = write_case(tmp_path / "ünïcode_ケース", missing=(2,))
    assert cli.main(["--case", str(d), "--out", str(tmp_path / "out")]) == cli.EXIT_OK
    r = json.loads((tmp_path / "out" / "BG_00_result.json").read_text(encoding="utf-8"))
    assert {p["name"]: p["status"] for p in r["parts"]}["bolt_1"] == ABSENT


@pytest.mark.skipif(not (DATA / "testcase2" / "BG_00.png").exists(), reason="sample data not present")
def test_end_to_end_testcase2(tmp_path: Path) -> None:
    """Full CLI run on the provided TestCase2: the two plate bolts are missing in the photo."""
    assert cli.main(["--case", str(DATA / "testcase2"), "--out", str(tmp_path), "--quiet"]) == cli.EXIT_OK
    r = json.loads((tmp_path / "BG_00_result.json").read_text(encoding="utf-8"))
    st = {p["name"]: p["status"] for p in r["parts"]}
    assert st["Bolts_M8_1"] == ABSENT and st["Bolts_M8_2"] == ABSENT
    assert st["Bolts_M8_3"] == PRESENT and st["Bolts_M8_4"] == PRESENT and st["Box"] == PRESENT
    assert r["summary"]["NOT_VISIBLE_IN_CAD_VIEW"] == 24
    for f in ("BG_00_report.png", "BG_00_overlay_real.jpg", "BG_00_overlay_cad.jpg", "case_summary.json"):
        assert (tmp_path / f).stat().st_size > 1000


def test_cli_unicode_path_on_cp1252_console(tmp_path: Path) -> None:
    """Regression (bug #4), reproduced the way it failed: a Windows cp1252 console
    cannot encode the case name; the run used to exit 1 *after* writing results."""
    import os
    import subprocess
    import sys

    d = write_case(tmp_path / "ünïcode_ケース")
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    root = Path(__file__).resolve().parents[1]
    p = subprocess.run(
        [sys.executable, str(root / "main.py"), "--case", str(d), "--out", str(tmp_path / "o")],
        env=env,
        capture_output=True,
        cwd=root,
        timeout=300,
    )
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-500:]


def _close(a: object, b: object, tol: float = 1e-3) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b, strict=True))
    if isinstance(a, float | int) and isinstance(b, float | int) and not isinstance(a, bool):
        return abs(a - b) <= tol
    return a == b


def test_cad_cache_gives_same_result(tmp_path: Path) -> None:
    """Upgrade 4: CAD-side results are cached on the CaseModel and reused for the next photo.
    A warm cache must give the same per-part output as a fresh model: identical statuses,
    numbers equal up to last-digit float noise (SIMD summation order varies between calls)."""
    write_case(tmp_path, missing=(3,))
    model = CaseModel(discover_case(tmp_path))
    first = analyse_image(model, tmp_path / "BG_00.png")
    warm = analyse_image(model, tmp_path / "BG_00.png")
    fresh = analyse_image(CaseModel(discover_case(tmp_path)), tmp_path / "BG_00.png")
    for res in (warm, fresh):
        assert [p.decision.status for p in res.parts] == [p.decision.status for p in first.parts]
        assert _close([p.as_dict() for p in res.parts], [p.as_dict() for p in first.parts])


def test_cad_cache_keys_are_per_part(tmp_path: Path) -> None:
    """Regression (upgrade 4 bug): a loop variable named ``key`` shadowed the cache key, so
    after the first match every part stored and read templates under the key 'outline' and
    parts got each other's templates (washers matched with nut outlines on the real data)."""
    write_case(tmp_path)
    model = CaseModel(discover_case(tmp_path))
    analyse_image(model, tmp_path / "BG_00.png")
    tmpl_keys = [k for k in model.cache if isinstance(k, tuple) and k[0] == "tmpl"]
    assert tmpl_keys
    names = {r.name for r in model.visible}
    assert all(isinstance(k[1], int) and k[2] in names for k in tmpl_keys)
    assert {k[2] for k in tmpl_keys} == names
