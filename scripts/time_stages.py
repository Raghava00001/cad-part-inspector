"""Time the pipeline per photo, split into registration (ECC) and everything else.

    python scripts/time_stages.py [ROUNDS]     # default 2 rounds over the 5 provided photos

Run it from the root of any checkout of this repository (for a before/after comparison, from a
git worktree of the older commit). One CaseModel per case and round, as in `main.py --all data`.
"""

from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import partcheck.pipeline as pl  # noqa: E402
from partcheck.io import discover_case  # noqa: E402

_align = pl.estimate_alignment
_align_times: list[float] = []


def _timed_alignment(*a, **k):  # type: ignore[no-untyped-def]
    t = time.perf_counter()
    r = _align(*a, **k)
    _align_times.append(time.perf_counter() - t)
    return r


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    pl.estimate_alignment = _timed_alignment
    labels = json.loads(Path("data/labels.json").read_text(encoding="utf-8"))["cases"]
    total, align = [], []
    for _ in range(rounds):
        for case, imgs in labels.items():
            model = pl.CaseModel(discover_case(Path("data") / case))
            for img in imgs:
                r = pl.analyse_image(model, Path("data") / case / img)
                total.append(r.runtime_s)
                align.append(_align_times[-1])
    rest = [t - a for t, a in zip(total, align, strict=True)]
    print(
        f"n={len(total)} total mean {st.mean(total):.2f}s | alignment mean {st.mean(align):.2f}s | "
        f"everything else mean {st.mean(rest):.2f}s (median {st.median(rest):.2f})"
    )


if __name__ == "__main__":
    main()
