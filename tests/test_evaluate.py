"""Scoring of the placement prototype in scripts/evaluate.py against labels.json 'displaced'."""

from __future__ import annotations

import json
import sys

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import evaluate  # noqa: E402


def _row(part: str, placement: str | None, gt: str = "PRESENT", gt_placement: str = "IN_PLACE") -> dict:
    return {"part": part, "gt": gt, "pred": "PRESENT", "placement": placement, "gt_placement": gt_placement}


def test_placement_metrics_separates_true_and_false_flags() -> None:
    runs = [
        {"rows": [_row("a", "MISPLACED", gt_placement="DISPLACED"), _row("b", "OK"), _row("c", "UNCERTAIN")]},
        {"rows": [_row("a", "UNCERTAIN", gt_placement="DISPLACED"), _row("b", "WRONG_SIZE"), _row("c", "OK")]},
        # a missing part wrongly called PRESENT is a presence error, not a placement flag
        {"rows": [_row("d", "MISPLACED", gt="ABSENT"), _row("b", "OK"), _row("e", None)]},
    ]
    m = evaluate.placement_metrics(runs)
    assert m["displaced_checked"] == 2 and m["displaced_flagged"] == 1 and m["displaced_uncertain"] == 1
    assert m["in_place_checked"] == 5 and m["false_flags"] == 1
    assert m["false_flag_rate"] == 0.2
    assert m["photos"] == 3 and m["photos_with_false_flags"] == 1


def test_labels_mark_the_moved_bolt_as_displaced() -> None:
    labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))["cases"]
    moved = labels["main"]["BG_00_TestImage2.png"]["displaced"]
    assert set(moved) == {"large_washer_1", "hex nut style 1 gradeab_iso-7_BRep_1.021"}
    others = [lab for case in labels.values() for img, lab in case.items() if img != "BG_00_TestImage2.png"]
    assert all(not lab.get("displaced") for lab in others)
