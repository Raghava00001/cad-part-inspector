"""Upgrade 5: the static HTML demo page (scripts/make_index.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import main as cli
from tests.conftest import ROOT
from tests.synth import write_case

sys.path.insert(0, str(ROOT / "scripts"))
import make_index  # noqa: E402


def test_index_lists_every_part_and_links_existing_images(tmp_path: Path) -> None:
    case = write_case(tmp_path / "data" / "synth", missing=(3,), moved={4: (0, 11)})
    (case / "placement.json").write_text(json.dumps({"position_tol": [4, 8], "size_tol": [0.08, 0.15]}))
    results = tmp_path / "results"
    cli.run_case(case, results / "synth", quiet=True)
    (results / "metrics.json").write_text(
        json.dumps(
            {
                "real": {
                    "images": 1,
                    "parts": 5,
                    "gt_absent": 1,
                    "absent_recall": 1.0,
                    "absent_caught_or_flagged": 1.0,
                    "missed_absent_called_present": 0,
                    "false_alarms_present_called_absent": 0,
                    "placement": {"flagged_misplaced_or_wrong_size": 1, "parts_checked": 3},
                },
                "runtime_per_image_s": {"mean": 1.0, "median": 1.0, "n": 1},
                "failures": [],
            }
        )
    )
    page = make_index.build(results)
    for name in ("box", "bolt_1", "bolt_2", "bolt_3", "bolt_4", "hidden_nut"):
        assert name in page
    assert "ABSENT" in page and "MISPLACED" in page  # bolt_2 missing, bolt_3 moved
    assert "100.0%" in page  # metrics table rendered
    src = page.split("<img class='report' src='")[1].split("'")[0]
    assert (results / src).exists()


def test_index_escapes_html_in_names(tmp_path: Path) -> None:
    parts = [{"NodeId": 0, "Name": "box", "StencilValue": 1}]
    parts += [{"NodeId": 0, "Name": f"<b>bolt_{v - 1}</b>", "StencilValue": v} for v in (2, 3, 4, 5)]
    case = write_case(tmp_path / "data" / "esc", parts=parts)
    cli.run_case(case, tmp_path / "results" / "esc", quiet=True)
    page = make_index.build(tmp_path / "results")
    assert "&lt;b&gt;bolt_1&lt;/b&gt;" in page and "<b>bolt_1</b>" not in page


def test_index_without_results_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no results"):
        make_index.build(tmp_path)
