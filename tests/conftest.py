from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from partcheck.io import discover_case  # noqa: E402
from partcheck.pipeline import CaseModel, ImageResult, analyse_image  # noqa: E402
from tests.synth import write_case  # noqa: E402

DATA = ROOT / "data"


def run_synth(d: Path, **kw: object) -> ImageResult:
    write_case(d, **kw)  # type: ignore[arg-type]
    return analyse_image(CaseModel(discover_case(d)), d / "BG_00.png")


def status(res: ImageResult) -> dict[str, str]:
    return {p.region.name: p.decision.status for p in res.parts}


@pytest.fixture(scope="session")
def synth_all_present(tmp_path_factory: pytest.TempPathFactory) -> ImageResult:
    return run_synth(tmp_path_factory.mktemp("all"))


@pytest.fixture(scope="session")
def synth_missing(tmp_path_factory: pytest.TempPathFactory) -> ImageResult:
    return run_synth(tmp_path_factory.mktemp("missing"), missing=(3,))
