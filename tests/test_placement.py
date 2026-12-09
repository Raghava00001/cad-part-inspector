"""Problem 2 prototype: placement (MISPLACED / WRONG_SIZE / OK) on synthetic and real photos."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from partcheck.decide import PRESENT
from partcheck.io import InputError, discover_case
from partcheck.pipeline import CaseModel, ImageResult, analyse_image
from partcheck.placement import MISPLACED, OK, WRONG_SIZE, across_flats_px, load_placement_config
from tests.conftest import DATA
from tests.synth import write_case

# the synthetic scene is small (bolts ~52 px across flats), so its tolerances are in a few px
SYNTH_CFG = {"position_tol": [4, 8], "size_tol": [0.08, 0.15]}


def run(d: Path, cfg: dict | None = SYNTH_CFG, **kw: object) -> ImageResult:
    write_case(d, **kw)  # type: ignore[arg-type]
    if cfg is not None:
        (d / "placement.json").write_text(json.dumps(cfg))
    return analyse_image(CaseModel(discover_case(d)), d / "BG_00.png")


def placement(res: ImageResult) -> dict[str, str | None]:
    return {p.region.name: None if p.placement is None else p.placement.status for p in res.parts}


def test_correct_assembly_all_ok(tmp_path: Path) -> None:
    pl = placement(run(tmp_path))
    assert pl["box"] is None  # large part: not checked
    assert {pl[f"bolt_{i}"] for i in range(1, 5)} == {OK}


def test_moved_bolt_is_misplaced(tmp_path: Path) -> None:
    res = run(tmp_path, moved={3: (0, 11)})
    st = {p.region.name: p.decision.status for p in res.parts}
    pl = placement(res)
    assert st["bolt_2"] == PRESENT  # present, just in the wrong place
    assert pl["bolt_2"] == MISPLACED
    assert {pl["bolt_1"], pl["bolt_3"], pl["bolt_4"]} == {OK}


def test_known_limit_homography_absorbs_part_of_a_move(tmp_path: Path) -> None:
    """Documented limitation: in this sparse toy scene the 8-DoF global homography bends to
    follow a horizontally moved bolt, so only part of the 11 px move is left as residual.
    (In the real main case the box edges dominate the fit and the moved washer is caught.)"""
    res = run(tmp_path, moved={3: (11, 0)})
    p = next(p for p in res.parts if p.region.name == "bolt_2").placement
    assert p is not None and p.residual_px < 11 * 0.7


def test_bigger_bolt_is_wrong_size(tmp_path: Path) -> None:
    pl = placement(run(tmp_path, scaled={4: 1.2}))
    assert pl["bolt_3"] == WRONG_SIZE
    assert pl["bolt_1"] == OK


def test_absent_part_has_no_placement(tmp_path: Path) -> None:
    res = run(tmp_path, missing=(3,))
    p = next(p for p in res.parts if p.region.name == "bolt_2")
    assert p.decision.status != PRESENT and p.placement is None
    assert res.as_dict()["parts"][2]["placement"] is None


def test_scale_reference_gives_mm(tmp_path: Path) -> None:
    cfg = {"position_tol": [0.5, 1.0], "scale_reference": {"part": "bolt_1", "across_flats_mm": 13.0}}
    res = run(tmp_path, cfg=cfg, moved={3: (0, 11)})
    model = CaseModel(discover_case(tmp_path))
    af = across_flats_px(next(r for r in model.visible if r.name == "bolt_1"))
    assert 48 <= af <= 56  # hexagon of circumradius 30 px: 52 px across flats
    p = next(p for p in res.parts if p.region.name == "bolt_2").placement
    assert p is not None and p.residual_mm is not None
    assert p.residual_mm == pytest.approx(p.residual_px * 13.0 / af, rel=1e-6)
    assert p.status == MISPLACED  # 11 px * 0.25 mm/px ~ 2.7 mm > 1.0 mm


@pytest.mark.parametrize(
    "cfg, msg",
    [
        ("{not json", "malformed"),
        ({"position_tol": [5, 3]}, "ok < bad"),
        ({"size_tol": ["a", 1]}, "malformed"),
        ({"scale_reference": {"part": "no_such_part", "across_flats_mm": 13}}, "not visible"),
        ({"scale_reference": {"part": "bolt_1", "across_flats_mm": 0}}, "positive"),
    ],
)
def test_bad_placement_config_rejected(tmp_path: Path, cfg: object, msg: str) -> None:
    write_case(tmp_path)
    (tmp_path / "placement.json").write_text(cfg if isinstance(cfg, str) else json.dumps(cfg))
    with pytest.raises(InputError, match=msg):
        CaseModel(discover_case(tmp_path))


def test_no_config_uses_defaults(tmp_path: Path) -> None:
    write_case(tmp_path)
    cfg = load_placement_config(tmp_path, CaseModel(discover_case(tmp_path)).visible)
    assert cfg.unit == "px" and cfg.mm_per_px is None


def test_real_displaced_bolt_flagged_and_original_clean() -> None:
    """main/BG_00_TestImage2: the top-right bolt was pasted back displaced -> its washer is MISPLACED.
    The original photo must have no MISPLACED / WRONG_SIZE part."""
    model = CaseModel(discover_case(DATA / "main"))
    moved = placement(analyse_image(model, DATA / "main" / "BG_00_TestImage2.png"))
    assert moved["large_washer_1"] == MISPLACED
    orig = placement(analyse_image(model, DATA / "main" / "BG_00.png"))
    assert not {MISPLACED, WRONG_SIZE} & set(orig.values())


def test_placement_json_is_not_a_parts_json_candidate(tmp_path: Path) -> None:
    """Regression: with placement.json in the case folder, discovery warned about two parts-JSON
    candidates (and would pick placement.json if it sorted first)."""
    write_case(tmp_path)
    (tmp_path / "placement.json").write_text(json.dumps({"position_tol": [4, 8]}), encoding="utf-8")
    inputs = discover_case(tmp_path)
    assert inputs.json_path.name != "placement.json"
    assert not any("parts JSON" in w for w in inputs.warnings)
