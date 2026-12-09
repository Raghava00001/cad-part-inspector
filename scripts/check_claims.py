"""Claims check: every number in the README results section must come from a run.

    python scripts/check_claims.py           # verify (exit 1 on any mismatch)
    python scripts/check_claims.py --write   # regenerate the README block from metrics.json

The README block between <!-- METRICS:BEGIN --> and <!-- METRICS:END --> is
rendered from results/metrics.json (written by scripts/evaluate.py). This
script also checks that the artefacts the README points at actually exist.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- METRICS:BEGIN -->", "<!-- METRICS:END -->"


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


SETS = (
    ("real", "Provided photos (calibration set)"),
    ("synthetic", "Synthetic v1 (held out at first; inspected during the upgrade work)"),
    ("synthetic_v2", "Synthetic v2 (new held-out set, seed 2027; never tuned on)"),
)


def _variant_table(m: dict, key: str, title: str) -> list[str]:
    rows = m.get(key, {})
    if not rows:
        return []
    out = [
        "",
        title,
        "",
        "| Variant | Parts | Missing | Coverage | Accuracy on decided | ABSENT recall | "
        "Missed (called PRESENT) | False alarms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, s in rows.items():
        out.append(
            f"| {k} | {s['parts']} | {s['gt_absent']} | {pct(s['coverage'])} | {pct(s['accuracy_on_decided'])} | "
            f"{pct(s['absent_recall'])} | {s['missed_absent_called_present']} | "
            f"{s['false_alarms_present_called_absent']} |"
        )
    return out


def render(m: dict) -> str:
    lines = [
        BEGIN,
        "",
        "| Set | Images | Parts judged | Missing parts | Coverage (decided) | Accuracy on decided | "
        "ABSENT precision | ABSENT recall | Missing parts caught or flagged | Missing parts called PRESENT | "
        "False alarms (present called ABSENT) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in SETS:
        if key not in m:
            continue
        s = m[key]
        lines.append(
            f"| {label} | {s['images']} | {s['parts']} | {s['gt_absent']} | {pct(s['coverage'])} | "
            f"{pct(s['accuracy_on_decided'])} | {pct(s['absent_precision'])} | {pct(s['absent_recall'])} | "
            f"{pct(s['absent_caught_or_flagged'])} | {s['missed_absent_called_present']} | "
            f"{s['false_alarms_present_called_absent']} |"
        )
    lines += _variant_table(m, "synthetic_v2_by_variant", "Synthetic v2 by variant family (5 photos each):")
    lines += _variant_table(m, "synthetic_by_variant", "Synthetic v1 by variant (each on all 5 provided photos):")
    lines += [
        "",
        "Placement check (Problem 2 prototype), on truly present parts that got a placement status. The only "
        "displaced parts are the bolt washer and nut moved in `BG_00_TestImage2` (labels.json `displaced`), "
        "and they stay displaced in every synthetic variant of that photo; a MISPLACED / WRONG_SIZE on any "
        "other part is a false flag:",
        "",
        "| Set | Parts checked | Displaced parts checked | Displaced → MISPLACED | Displaced → UNCERTAIN | "
        "In-place parts checked | False flags | False-flag rate | Photos with a false flag |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in SETS:
        pl = m.get(key, {}).get("placement")
        if not pl:
            continue
        lines.append(
            f"| {label.split(' (')[0]} | {pl['parts_checked']} | {pl['displaced_checked']} | "
            f"{pl['displaced_flagged']} | {pl['displaced_uncertain']} | {pl['in_place_checked']} | "
            f"{pl['false_flags']} | {pct(pl['false_flag_rate'])} | {pl['photos_with_false_flags']} of {pl['photos']} |"
        )
    flags = m.get("placement_flags_real", [])
    if flags:
        lines += ["", "Placement flags on the provided photos:", ""]
        for f in flags:
            lines.append(f"* {f['case']} / `{f['image']}`: `{f['part']}` → {f['placement']}")
    rt = m["runtime_per_image_s"]
    lines += [
        "",
        f"Runtime per photo (analysis incl. placement check, CPU, {rt['n']} runs): mean **{rt['mean']} s**, "
        f"median {rt['median']} s, max {rt['max']} s.",
        "",
        END,
    ]
    return "\n".join(lines)


def main() -> int:
    metrics_p = ROOT / "results" / "metrics.json"
    readme_p = ROOT / "README.md"
    if not metrics_p.exists():
        print("results/metrics.json missing - run `python scripts/evaluate.py` first")
        return 1
    m = json.loads(metrics_p.read_text(encoding="utf-8"))
    block = render(m)
    text = readme_p.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print("README has no METRICS block")
        return 1
    current = text[text.index(BEGIN) : text.index(END) + len(END)]
    if "--write" in sys.argv:
        readme_p.write_text(text.replace(current, block), encoding="utf-8")
        print("README metrics block regenerated from results/metrics.json")
        return 0

    problems = []
    if current != block:
        problems.append("README metrics block differs from results/metrics.json (run with --write after evaluate)")
    for f in m.get("failures", []):
        if not (ROOT / "results" / f["crop"]).exists():
            problems.append(f"failure crop missing: {f['crop']}")
    labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))["cases"]
    for case, imgs in labels.items():
        for img in imgs:
            stem = Path(img).stem
            for suffix in ("_report.png", "_result.json"):
                if not (ROOT / "results" / case / f"{stem}{suffix}").exists():
                    problems.append(f"missing results/{case}/{stem}{suffix} (run `python main.py --all data`)")
    docs = ("docs/ARCHITECTURE.md", "docs/BUG_HUNT.md", "docs/LABELLING.md", "SUBMISSION.md", "DEFENSE_GUIDE.md")
    for doc in docs:
        if not (ROOT / doc).exists():
            problems.append(f"missing {doc}")
    if problems:
        print("CLAIMS CHECK FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    n_fail = len(m.get("failures", []))
    print(f"Claims check OK: README numbers match results/metrics.json; {n_fail} failure crops present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
