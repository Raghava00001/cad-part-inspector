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


def render(m: dict) -> str:
    lines = [
        BEGIN,
        "",
        "| Set | Images | Parts judged | Missing parts | Coverage (decided) | Accuracy on decided | "
        "ABSENT precision | ABSENT recall | Missing parts caught or flagged | Missing parts called PRESENT | "
        "False alarms (present called ABSENT) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    sets = (("real", "Provided photos (calibration set)"), ("synthetic", "Synthetic robustness set (held out)"))
    for key, label in sets:
        if key not in m:
            continue
        s = m[key]
        lines.append(
            f"| {label} | {s['images']} | {s['parts']} | {s['gt_absent']} | {pct(s['coverage'])} | "
            f"{pct(s['accuracy_on_decided'])} | {pct(s['absent_precision'])} | {pct(s['absent_recall'])} | "
            f"{pct(s['absent_caught_or_flagged'])} | {s['missed_absent_called_present']} | "
            f"{s['false_alarms_present_called_absent']} |"
        )
    lines += [
        "",
        "Synthetic set by variant (each variant applied to all 5 provided photos):",
        "",
        "| Variant | Parts | Missing | Coverage | Accuracy on decided | ABSENT recall | "
        "Missed (called PRESENT) | False alarms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, s in m.get("synthetic_by_variant", {}).items():
        lines.append(
            f"| {k} | {s['parts']} | {s['gt_absent']} | {pct(s['coverage'])} | {pct(s['accuracy_on_decided'])} | "
            f"{pct(s['absent_recall'])} | {s['missed_absent_called_present']} | "
            f"{s['false_alarms_present_called_absent']} |"
        )
    rt = m["runtime_per_image_s"]
    lines += [
        "",
        f"Runtime per photo (analysis only, CPU, {rt['n']} runs): mean **{rt['mean']} s**, "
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
    for doc in ("docs/ARCHITECTURE.md", "docs/BUG_HUNT.md", "docs/LABELLING.md", "SUBMISSION.md", "DEFENSE_GUIDE.md"):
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
