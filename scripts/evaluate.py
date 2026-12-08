"""Measure the pipeline on the labelled photos and on a synthetic robustness set.

    python scripts/evaluate.py [--data data] [--out results] [--quick]

Real set      : the provided photos, labelled by hand in data/labels.json.
                The decision thresholds were chosen while looking at these
                photos, so these numbers are optimistic (calibration set).
Synthetic set : generated here, deterministically, from the real photos and
                NOT used to choose any threshold (held-out robustness check):
                * photometric / geometric perturbations - labels unchanged
                * clutter patches pasted on the background - labels unchanged
                * a part (and whatever sits on it) digitally removed by
                  inpainting - those parts become ABSENT

Positive class for precision/recall = ABSENT (the defect we must catch).
UNCERTAIN is not a decision: it is reported separately as "flagged".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from partcheck.decide import ABSENT, PRESENT, UNCERTAIN  # noqa: E402
from partcheck.io import discover_case, read_image  # noqa: E402
from partcheck.pipeline import CaseModel, ImageResult, analyse_image  # noqa: E402

Perturb = Callable[[np.ndarray, np.random.RandomState], np.ndarray]


# ----------------------------------------------------------------- perturbations
def _gamma(g: float) -> Perturb:
    lut = (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8)
    return lambda im, rs: cv2.LUT(im, lut)


def _rot_scale(deg: float, sc: float) -> Perturb:
    def f(im: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
        h, w = im.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, sc)
        return cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    return f


def _shift(dx: int, dy: int) -> Perturb:
    def f(im: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REFLECT)

    return f


def _jpeg(q: int) -> Perturb:
    def f(im: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return f


def _noise(sigma: float) -> Perturb:
    return lambda im, rs: np.clip(im + rs.normal(0, sigma, im.shape), 0, 255).astype(np.uint8)


def _grey(im: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def _uneven_light(im: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
    h, w = im.shape[:2]
    ramp = np.linspace(0.55, 1.3, w, dtype=np.float32)[None, :, None]
    return np.clip(im.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


PERTURBATIONS: dict[str, Perturb] = {
    "dark_gamma1.8": _gamma(1.8),
    "bright_gamma0.55": _gamma(0.55),
    "uneven_light": _uneven_light,
    "blur_sigma3": lambda im, rs: cv2.GaussianBlur(im, (0, 0), 3),
    "noise_sigma12": _noise(12),
    "jpeg_q25": _jpeg(25),
    "rotate3_scale0.95": _rot_scale(3, 0.95),
    "shift_60_-40px": _shift(60, -40),
    "greyscale": _grey,
}


def clutter(im: np.ndarray, H: np.ndarray, stencil: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
    """Paste 6 random textured patches on the *background* (never over a CAD part)."""
    out = im.copy()
    h, w = im.shape[:2]
    obj = cv2.warpPerspective((stencil > 0).astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    obj = cv2.dilate(obj, np.ones((41, 41), np.uint8))
    placed = 0
    for _ in range(200):
        ph, pw = rs.randint(h // 12, h // 6), rs.randint(w // 12, w // 6)
        y, x = rs.randint(0, h - ph), rs.randint(0, w - pw)
        if obj[y : y + ph, x : x + pw].any():
            continue
        sy, sx = rs.randint(0, h - ph), rs.randint(0, w - pw)
        patch = np.ascontiguousarray(im[sy : sy + ph, sx : sx + pw][::-1])  # flipped texture from elsewhere
        out[y : y + ph, x : x + pw] = patch
        placed += 1
        if placed == 6:
            break
    return out


def remove_parts(im: np.ndarray, masks: list[np.ndarray], H: np.ndarray) -> np.ndarray:
    """Inpaint the union of CAD part masks (warped into the photo) - simulates a missing part."""
    h, w = im.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for mk in masks:
        m |= cv2.warpPerspective(mk.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return im
    pad = 60
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(w, xs.max() + pad), min(h, ys.max() + pad)
    out = im.copy()
    out[y0:y1, x0:x1] = cv2.inpaint(im[y0:y1, x0:x1], m[y0:y1, x0:x1], 9, cv2.INPAINT_TELEA)
    return out


# ----------------------------------------------------------------- scoring
def score(res: ImageResult, absent: set[str], ignore: set[str]) -> list[dict]:
    rows = []
    for p in res.parts:
        if p.region.name in ignore:
            continue
        rows.append(
            {
                "part": p.region.name,
                "gt": ABSENT if p.region.name in absent else PRESENT,
                "pred": p.decision.status,
                "confidence": p.decision.confidence,
            }
        )
    return rows


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    conf = {g: {s: 0 for s in (PRESENT, ABSENT, UNCERTAIN)} for g in (PRESENT, ABSENT)}
    for r in rows:
        conf[r["gt"]][r["pred"]] += 1
    tp, fn_p = conf[ABSENT][ABSENT], conf[ABSENT][PRESENT]
    fp = conf[PRESENT][ABSENT]
    decided = n - conf[PRESENT][UNCERTAIN] - conf[ABSENT][UNCERTAIN]
    correct = conf[PRESENT][PRESENT] + conf[ABSENT][ABSENT]
    n_abs = sum(conf[ABSENT].values())

    def r3(v: float | None) -> float | None:
        return None if v is None else round(v, 3)

    return {
        "parts": n,
        "gt_absent": n_abs,
        "confusion_gt_x_pred": conf,
        "coverage": r3(decided / n if n else None),  # share of parts with a PRESENT/ABSENT call
        "accuracy_on_decided": r3(correct / decided if decided else None),
        "absent_precision": r3(tp / (tp + fp) if tp + fp else None),
        "absent_recall": r3(tp / n_abs if n_abs else None),
        # missing part either called ABSENT or flagged UNCERTAIN for a human: still caught
        "absent_caught_or_flagged": r3((tp + conf[ABSENT][UNCERTAIN]) / n_abs if n_abs else None),
        "missed_absent_called_present": fn_p,
        "false_alarms_present_called_absent": fp,
    }


def crop_pair(model: CaseModel, res: ImageResult, name: str) -> np.ndarray | None:
    """Photo crop (expected outline in red) next to the CAD crop - for the failure gallery."""
    pr = next((p for p in res.parts if p.region.name == name), None)
    if pr is None or res.real_image is None:
        return None
    x, y, w, h = pr.region.bbox
    p = int(0.6 * max(w, h)) + 20
    cs, _ = cv2.findContours(pr.region.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    real = res.real_image.copy()
    rc = [
        cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float64), res.alignment.H).astype(np.int32) for c in cs
    ]
    cv2.drawContours(real, rc, -1, (0, 0, 255), 3)
    cad = model.cad.copy()
    cv2.drawContours(cad, cs, -1, (0, 0, 255), 3)
    cx, cy = x + w // 2, y + h // 2
    tiles = []
    for im, (ox, oy) in (
        (real, tuple(cv2.perspectiveTransform(np.float64([[[cx, cy]]]), res.alignment.H)[0, 0])),
        (cad, (cx, cy)),
    ):
        ox, oy = int(ox), int(oy)
        c = im[max(0, oy - p - h // 2) : oy + p + h // 2, max(0, ox - p - w // 2) : ox + p + w // 2]
        tiles.append(cv2.resize(c, (360, 360)))
    return np.hstack(tiles)


# ----------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quick", action="store_true", help="real set only (no synthetic)")
    a = ap.parse_args()
    labels = json.loads((a.data / "labels.json").read_text(encoding="utf-8"))["cases"]
    fail_dir = a.out / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    failures: list[dict] = []
    times: list[float] = []

    def record(
        set_name: str,
        variant: str,
        case: str,
        img: str,
        model: CaseModel,
        res: ImageResult,
        absent: set[str],
        ignore: set[str],
    ) -> None:
        rows = score(res, absent, ignore)
        times.append(res.runtime_s)
        runs.append(
            {
                "set": set_name,
                "variant": variant,
                "case": case,
                "image": img,
                "runtime_s": round(res.runtime_s, 2),
                "alignment": res.alignment.method,
                "rows": rows,
            }
        )
        for r in rows:
            wrong = r["pred"] != UNCERTAIN and r["pred"] != r["gt"]
            if wrong or (r["gt"] == ABSENT and r["pred"] == UNCERTAIN):
                tag = f"{set_name}_{case}_{Path(img).stem}_{variant}_{r['part']}".replace(" ", "_").replace("/", "_")
                tag = "".join(ch for ch in tag if ch.isalnum() or ch in "._-")[:120]
                pair = crop_pair(model, res, r["part"])
                if pair is not None:
                    cv2.imwrite(str(fail_dir / f"{tag}.jpg"), pair)
                failures.append(
                    {
                        **r,
                        "set": set_name,
                        "variant": variant,
                        "case": case,
                        "image": img,
                        "kind": "wrong call" if wrong else "missing part flagged UNCERTAIN",
                        "crop": f"failures/{tag}.jpg",
                    }
                )

    t_all = time.perf_counter()
    for case, imgs in labels.items():
        model = CaseModel(discover_case(a.data / case))
        for img, lab in imgs.items():
            absent, ignore = set(lab["absent"]), set(lab.get("ignore", []))
            path = a.data / case / img
            res = analyse_image(model, path)
            record("real", "original", case, img, model, res, absent, ignore)
            print(f"[real] {case}/{img}: {res.counts()}  {res.runtime_s:.1f}s", flush=True)
            if a.quick:
                continue
            base = read_image(path, "Real photo", grayscale_ok=False)
            H = res.alignment.H
            tmp = a.out / "_tmp_eval.png"
            variants: list[tuple[str, np.ndarray, set[str]]] = []
            for vname, fn in PERTURBATIONS.items():
                variants.append((vname, fn(base, np.random.RandomState(7)), absent))
            variants.append(("background_clutter", clutter(base, H, model.stencil, np.random.RandomState(11)), absent))
            # digital removals: two present, compact parts (+ whatever sits on them)
            cands = sorted(
                (
                    p
                    for p in res.parts
                    if p.region.name not in absent | ignore and not p.features.large and p.region.area >= 2000
                ),
                key=lambda p: p.region.stencil,
            )
            for pick in {cands[0].region.name, cands[len(cands) // 2].region.name} if cands else set():
                target = next(p for p in res.parts if p.region.name == pick)
                tx, ty, tw, th = target.region.bbox
                stack = [
                    p
                    for p in res.parts
                    if p is target
                    or (
                        p.region.area < target.region.area
                        and not p.features.large
                        and tx <= p.region.bbox[0] + p.region.bbox[2] / 2 <= tx + tw
                        and ty <= p.region.bbox[1] + p.region.bbox[3] / 2 <= ty + th
                    )
                ]
                removed = {p.region.name for p in stack}
                variants.append(
                    (f"removed_{pick}", remove_parts(base, [p.region.mask for p in stack], H), absent | removed)
                )
            for vname, im, ab in variants:
                cv2.imwrite(str(tmp), im)
                r2 = analyse_image(model, tmp)
                record("synthetic", vname, case, img, model, r2, ab, ignore)
                print(f"   [syn] {vname:<40} {r2.counts()}  {r2.runtime_s:.1f}s", flush=True)
            tmp.unlink(missing_ok=True)

    out: dict = {"generated_by": "scripts/evaluate.py", "total_wall_s": round(time.perf_counter() - t_all, 1)}
    for set_name in ("real", "synthetic"):
        rows = [r for run in runs if run["set"] == set_name for r in run["rows"]]
        if rows:
            out[set_name] = metrics(rows)
            out[set_name]["images"] = sum(1 for run in runs if run["set"] == set_name)
    per_variant = {}
    for run in runs:
        if run["set"] != "synthetic":
            continue
        key = run["variant"] if not run["variant"].startswith("removed_") else "part_removed_inpainting"
        per_variant.setdefault(key, []).extend(run["rows"])
    out["synthetic_by_variant"] = {k: metrics(v) for k, v in sorted(per_variant.items())}
    out["runtime_per_image_s"] = {
        "mean": round(float(np.mean(times)), 2),
        "median": round(float(np.median(times)), 2),
        "max": round(float(np.max(times)), 2),
        "n": len(times),
    }
    out["failures"] = failures
    out["runs"] = runs
    (a.out / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "failures", "synthetic_by_variant")}, indent=2))
    print(f"failures/flags logged: {len(failures)}  -> {fail_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
