"""Print the per-photo and position tables for the README from results/<case>/*_result.json.

    python main.py --all data
    python scripts/readme_tables.py

Nothing here is typed by hand: the README tables are pasted from this output.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def short(name: str) -> str:
    return name.replace("hex nut style 1 gradeab_iso-7_BRep_", "nut ")


def main() -> None:
    labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))["cases"]
    print(
        "| Case / photo | Parts judged | PRESENT | ABSENT | UNCERTAIN | Called ABSENT | Truly missing (labels) | "
        "Agree |"
    )
    print("|---|---|---|---|---|---|---|---|")
    results = {}
    for case, imgs in labels.items():
        for img, lab in imgs.items():
            stem = Path(img).stem
            r = json.loads((ROOT / "results" / case / f"{stem}_result.json").read_text(encoding="utf-8"))
            results[(case, stem)] = r
            parts = r["parts"]
            st = {s: [p["name"] for p in parts if p["status"] == s] for s in ("PRESENT", "ABSENT", "UNCERTAIN")}
            truth = set(lab["absent"])
            agree = sum(
                1
                for p in parts
                if p["name"] not in lab["ignore"]
                and p["status"] != "UNCERTAIN"
                and (p["status"] == "ABSENT") == (p["name"] in truth)
            )
            called = ", ".join(short(n) for n in st["ABSENT"]) or "none"
            unc = f" (uncertain: {', '.join(short(n) for n in st['UNCERTAIN'])})" if st["UNCERTAIN"] else ""
            print(
                f"| {case} / `{img}` | {len(parts)} | {len(st['PRESENT'])} | {len(st['ABSENT'])} | "
                f"{len(st['UNCERTAIN'])} | {called}{unc} | {', '.join(short(n) for n in sorted(truth))} | "
                f"{agree}/{len(parts)} |"
            )

    print()
    base = {p["name"]: p for p in results[("main", "BG_00")]["parts"]}
    moved = {p["name"]: p for p in results[("main", "BG_00_TestImage2")]["parts"]}
    print("| Part | Offset in `BG_00` (px, x/y) | Offset in `BG_00_TestImage2` (px, x/y) | Change (px) |")
    print("|---|---|---|---|")
    rows = []
    for n, p in moved.items():
        if n not in base or p["status"] != "PRESENT" or base[n]["status"] != "PRESENT":
            continue
        a, b = base[n]["offset_px"], p["offset_px"]
        d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        rows.append((d, n, a, b))
    for d, n, a, b in sorted(rows, reverse=True)[:5]:
        print(f"| {short(n)} | ({a[0]:+.0f}, {a[1]:+.0f}) | ({b[0]:+.0f}, {b[1]:+.0f}) | {d:.1f} |")


if __name__ == "__main__":
    main()
