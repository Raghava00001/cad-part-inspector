"""Print the per-photo and placement tables for the README from results/<case>/*_result.json.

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
    print(
        "| Case / photo | Placement checked | OK | UNCERTAIN | MISPLACED | WRONG_SIZE | "
        "Flagged parts (residual, size ratio) |"
    )
    print("|---|---|---|---|---|---|---|")
    for (case, stem), r in results.items():
        pl = [p for p in r["parts"] if p.get("placement")]
        cnt = {
            s: sum(1 for p in pl if p["placement"]["status"] == s)
            for s in ("OK", "UNCERTAIN", "MISPLACED", "WRONG_SIZE")
        }
        flagged = []
        for p in pl:
            q = p["placement"]
            if q["status"] == "OK":
                continue
            mm = f" = {q['residual_mm']:.2f} mm" if q.get("residual_mm") is not None else ""
            flagged.append(f"{short(p['name'])} {q['status']} ({q['residual_px']:.1f} px{mm}, x{q['size_ratio']:.3f})")
        print(
            f"| {case} / `{stem}.png` | {len(pl)} | {cnt['OK']} | {cnt['UNCERTAIN']} | {cnt['MISPLACED']} | "
            f"{cnt['WRONG_SIZE']} | {'; '.join(flagged) or 'none'} |"
        )
    print()
    worst = []
    for (case, stem), r in results.items():
        for p in r["parts"]:
            q = p.get("placement")
            if q and not (case == "main" and stem == "BG_00_TestImage2" and q["status"] == "MISPLACED"):
                worst.append((q["residual_px"], abs(q["size_ratio"] - 1), case, stem, p["name"]))
    top = max(worst)
    print(f"Largest residual among the other parts: {top[0]:.1f} px ({top[4]} in {top[2]}/{top[3]})")
    w = max(worst, key=lambda x: x[1])
    print(f"Largest size deviation among them: {w[1]:.3f} ({w[4]} in {w[2]}/{w[3]})")


if __name__ == "__main__":
    main()
