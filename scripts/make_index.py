"""One-page HTML demo of everything in results/: metrics, report images, per-part tables, failures.

    python main.py --all data            # reports + result JSONs
    python scripts/evaluate.py           # metrics.json + failure crops (optional)
    python scripts/make_index.py         # -> results/index.html (open it in a browser)

No server and no extra dependency: a static page that links the existing images.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"PRESENT": "#2e9e3e", "ABSENT": "#d33", "UNCERTAIN": "#e69500", "OK": "#2e9e3e"}
FLAG = "#c0c"

CSS = """
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1300px;color:#222;padding:0 16px}
h1{margin-bottom:4px} h2{margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;margin:8px 0 16px;font-size:14px}
td,th{border:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top} th{background:#f5f5f5}
img.report{width:100%;border:1px solid #ccc} .muted{color:#777;font-size:13px}
.st{font-weight:600} .gallery{display:flex;flex-wrap:wrap;gap:12px}
.gallery figure{margin:0;width:400px} .gallery img{width:400px;border:1px solid #ccc}
.gallery figcaption{font-size:12px;color:#444} nav a{margin-right:12px}
"""


def esc(v: object) -> str:
    return html.escape("" if v is None else str(v))


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def status_cell(st: str | None) -> str:
    if st is None:
        return "<td class='muted'>-</td>"
    color = COLORS.get(st, FLAG if st in ("MISPLACED", "WRONG_SIZE") else "#555")
    return f"<td class='st' style='color:{color}'>{esc(st)}</td>"


def metrics_section(m: dict) -> str:
    rows = []
    for key, label in (
        ("real", "Provided photos (calibration)"),
        ("synthetic", "Synthetic v1 (held out, later inspected)"),
        ("synthetic_v2", "Synthetic v2 (new held-out set)"),
    ):
        if key not in m:
            continue
        s = m[key]
        pl = s.get("placement", {})
        rows.append(
            f"<tr><td>{esc(label)}</td><td>{s['images']}</td><td>{s['parts']}</td><td>{s['gt_absent']}</td>"
            f"<td>{pct(s['absent_recall'])}</td><td>{pct(s['absent_caught_or_flagged'])}</td>"
            f"<td>{s['missed_absent_called_present']}</td><td>{s['false_alarms_present_called_absent']}</td>"
            f"<td>{esc(pl.get('flagged_misplaced_or_wrong_size', '-'))} / {esc(pl.get('parts_checked', '-'))}</td></tr>"
        )
    rt = m.get("runtime_per_image_s", {})
    return (
        "<h2 id='metrics'>Measured results</h2><table><tr><th>Set</th><th>Images</th><th>Parts</th>"
        "<th>Missing</th><th>ABSENT recall</th><th>Caught or flagged</th><th>Missed</th><th>False alarms</th>"
        "<th>Placement flags / checked</th></tr>" + "".join(rows) + "</table>"
        f"<p class='muted'>Runtime per photo: mean {esc(rt.get('mean'))} s, median {esc(rt.get('median'))} s "
        f"({esc(rt.get('n'))} runs). Source: results/metrics.json.</p>"
    )


def photo_section(case: str, res: dict, rel_img: str) -> str:
    parts = res["parts"]
    rows = []
    for i, p in enumerate(parts, 1):
        pl = p.get("placement") or {}
        rows.append(
            f"<tr><td>{i}</td><td>{esc(p['name'])}</td>{status_cell(p['status'])}<td>{p['confidence']:.2f}</td>"
            f"{status_cell(pl.get('status'))}<td>{esc(pl.get('reason', ''))}</td><td>{esc(p['reason'])}</td></tr>"
        )
    hidden = ", ".join(h["name"] for h in res.get("not_visible_in_cad_view", [])) or "none"
    warn = "".join(f"<li>{esc(w)}</li>" for w in res.get("warnings", []))
    s = res["summary"]
    note = esc(res.get("placement_check", {}).get("note", ""))
    return (
        f"<h2 id='{esc(case)}-{esc(res['real_image'])}'>{esc(case)} / {esc(res['real_image'])}</h2>"
        f"<p>PRESENT {s['PRESENT']} &middot; ABSENT {s['ABSENT']} &middot; UNCERTAIN {s['UNCERTAIN']} &middot; "
        f"not visible in this CAD view {s['NOT_VISIBLE_IN_CAD_VIEW']} &middot; alignment "
        f"{esc(res['alignment']['method'])} &middot; {res['runtime_s']} s</p>"
        f"<a href='{esc(rel_img)}'><img class='report' src='{esc(rel_img)}' alt='report {esc(res['real_image'])}'></a>"
        + (f"<ul class='muted'>{warn}</ul>" if warn else "")
        + "<table><tr><th>#</th><th>Part</th><th>Presence</th><th>Conf.</th><th>Placement</th>"
        "<th>Placement detail</th><th>Why</th></tr>" + "".join(rows) + "</table>"
        f"<p class='muted'>Placement check: {note}</p>"
        f"<p class='muted'>Not visible in this CAD view: {esc(hidden)}</p>"
    )


def failures_section(m: dict, results: Path) -> str:
    figs = []
    for f in m.get("failures", []):
        if not (results / f["crop"]).exists():
            continue
        cap = (
            f"[{f['set']}] {f['case']}/{f['image']} - {f['variant']}<br><b>{f['part']}</b>: "
            f"truth {f['gt']}, called {f['pred']} ({f['kind']})"
        )
        figs.append(f"<figure><img src='{esc(f['crop'])}' alt='failure crop'><figcaption>{cap}</figcaption></figure>")
    if not figs:
        return ""
    return (
        "<h2 id='failures'>Failure cases</h2><p class='muted'>Left: photo with the expected outline (red). "
        "Right: CAD render.</p><div class='gallery'>" + "".join(figs) + "</div>"
    )


def build(results: Path) -> str:
    metrics_p = results / "metrics.json"
    m = json.loads(metrics_p.read_text(encoding="utf-8")) if metrics_p.exists() else {}
    sections, nav = [], []
    for res_p in sorted(results.glob("*/*_result.json")):
        case = res_p.parent.name
        res = json.loads(res_p.read_text(encoding="utf-8"))
        img = res_p.with_name(res_p.name.replace("_result.json", "_report.png"))
        sections.append(photo_section(case, res, img.relative_to(results).as_posix()))
        nav.append(f"<a href='#{esc(case)}-{esc(res['real_image'])}'>{esc(case)}/{esc(res['real_image'])}</a>")
    if not sections:
        raise SystemExit(f"no results in {results} - run `python main.py --all data` first")
    head = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>CAD Part Inspector - results</title>"
        f"<style>{CSS}</style></head><body><h1>CAD Part Inspector - results</h1>"
        "<p class='muted'>Generated by scripts/make_index.py from results/. Green = present in CAD and photo, "
        "red = absent in photo, orange = uncertain (review). Placement (Problem 2 prototype): magenta = "
        "MISPLACED / WRONG_SIZE.</p><nav>" + "".join(nav) + " <a href='#failures'>failures</a></nav>"
    )
    body = (metrics_section(m) if m else "") + "".join(sections) + failures_section(m, results)
    return head + body + "</body></html>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    out = a.results / "index.html"
    out.write_text(build(a.results), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
