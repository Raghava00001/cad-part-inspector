"""Per-part evidence computed on the CAD-aligned real photo.

Everything runs at a reduced *working scale* (long side ~1600 px). The CAD
render and the photo share geometry but not colour, material or lighting
(TestCase2's render even uses arbitrary false colours), so the CAD is used only
for *shape*:

* ``outline``: normalised cross-correlation (NCC) between the CAD part's
  edge-orientation field and the photo's, using only a thin band around the
  part's outline, searched over a small window of shift / in-plane rotation /
  scale. "Is there a boundary shaped like this part where it should be?"
* ``descriptor``: rotation-invariant colour histogram of the photo inside the
  matched footprint. Used by ``peers.py`` to compare a part with other
  instances of the same part type *in the same photo* (photo-to-photo, so no
  render/photo domain gap).
* ``struct`` (matching on the whole footprint) and the best shift / rotation /
  scale are reported as diagnostics and for the position check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .mask import PartRegion

WORK_LONG_SIDE = 1600
DESC_MEDIAN = 5  # median-filter size (work-scale px) for the appearance descriptor
DESC_BLOCKS = (16, 16, 8, 8)  # grey hist, a*b* hist, gradient hist, radial profile
DESC_LEN = sum(DESC_BLOCKS)


@dataclass
class PartFeatures:
    outline: float  # best NCC on the outline band, [-1, 1]
    struct: float  # best NCC on the whole footprint, [-1, 1]
    struct_at_zero: float  # footprint NCC at the globally aligned position
    dx: float  # best local shift (full-res px) of the outline match
    dy: float
    rot_deg: float  # best in-plane rotation of the CAD template
    scale: float  # best relative scale of the CAD template
    size_px: float  # part bbox diagonal (full-res px)
    large: bool  # part spans > 25% of the image diagonal
    work_area: int  # part area at working scale (px)
    descriptor: np.ndarray | None = field(default=None, repr=False)  # photo appearance at match

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("descriptor", None)
        return {k: (round(float(v), 4) if not isinstance(v, bool) else v) for k, v in d.items()}


def _orient_field(g: np.ndarray, p99: float) -> np.ndarray:
    """Doubled-angle gradient field (m*cos 2t, m*sin 2t).

    Doubling the angle makes the field invariant to edge polarity
    (dark-on-light vs light-on-dark differs between render and photo) while
    still telling a hexagon's straight sides from a hole's circle.
    """
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(np.clip(cv2.magnitude(gx, gy) / p99, 0, 1.5))  # compress: shape > contrast
    ang = np.arctan2(gy, gx)
    f = np.dstack([mag * np.cos(2 * ang), mag * np.sin(2 * ang)]).astype(np.float32)
    return cv2.GaussianBlur(f, (0, 0), 1.2)


def _p99(g: np.ndarray) -> float:
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.percentile(cv2.magnitude(gx, gy), 99)) + 1e-6


def _subpixel(res: np.ndarray, iy: int, ix: int) -> tuple[float, float]:
    """Parabolic interpolation of a correlation peak (offset in [-0.5, 0.5] per axis)."""

    def para(a: float, b: float, c: float) -> float:
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))

    fx = para(res[iy, ix - 1], res[iy, ix], res[iy, ix + 1]) if 0 < ix < res.shape[1] - 1 else 0.0
    fy = para(res[iy - 1, ix], res[iy, ix], res[iy + 1, ix]) if 0 < iy < res.shape[0] - 1 else 0.0
    return fx, fy


class FeatureExtractor:
    """Precomputes the working-scale representations of render and photo once."""

    # hex fasteners repeat every 60 deg, so -30..+20 covers every spin
    ROTATIONS: tuple[float, ...] = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0)
    SCALES: tuple[float, ...] = (1.0, 0.9, 1.1)

    def __init__(self, cad: np.ndarray, real_aligned: np.ndarray, cache: dict | None = None) -> None:
        """``cache``: a dict kept per CAD case (CaseModel.cache). Everything derived from the
        CAD alone (work image, part masks, templates) is stored there and reused for the
        next photo of the same case - exact, the results do not change."""
        if cad.shape[:2] != real_aligned.shape[:2]:
            raise ValueError("FeatureExtractor expects the photo already warped onto the CAD frame")
        h, w = cad.shape[:2]
        self.s = min(1.0, WORK_LONG_SIDE / max(h, w))
        self.cache = {} if cache is None else cache
        if "cad_gray" not in self.cache:
            self.cache["cad_gray"] = self._gray(cad)
        self.cad = self.cache["cad_gray"]
        self.real = self._gray(real_aligned)
        if "cad_p99" not in self.cache:
            self.cache["cad_p99"] = _p99(self.cad)
        self.cad_p99 = self.cache["cad_p99"]
        self.real_or = _orient_field(self.real, _p99(self.real))
        self.real_lab = self._lab(real_aligned)
        # appearance descriptor images, median-filtered: sensor noise and JPEG blocks
        # otherwise flip grey pixels across the a*/b* = 128 bin edge at random
        self.desc_grey = cv2.medianBlur(np.clip(self.real, 0, 255).astype(np.uint8), DESC_MEDIAN)
        self.desc_lab = cv2.medianBlur(self.real_lab, DESC_MEDIAN)
        # a grey-scale photo has (almost) no chroma variation
        self.grey = float(self.real_lab[..., 1].std() + self.real_lab[..., 2].std()) < 2.0
        gx = cv2.Sobel(self.real, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(self.real, cv2.CV_32F, 0, 1, ksize=3)
        self.real_grad = cv2.magnitude(gx, gy) / (float(np.percentile(cv2.magnitude(gx, gy), 99)) + 1e-6)
        self.shape = self.cad.shape

    # ------------------------------------------------------------ preprocessing
    def _resize(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)

    def _gray(self, img: np.ndarray) -> np.ndarray:
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = self._resize(g)
        # CLAHE equalises local contrast -> robustness to exposure / uneven light
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        return cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)

    def _lab(self, img: np.ndarray) -> np.ndarray:
        c = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(self._resize(c), cv2.COLOR_BGR2LAB)

    def work_mask(self, region: PartRegion) -> np.ndarray:
        key = ("mask", region.stencil, region.name)
        if key not in self.cache:
            self.cache[key] = self._resize(region.mask.astype(np.uint8)) > 0
        return self.cache[key]

    def _template_cached(
        self, key: tuple, m: np.ndarray, c: tuple[float, float], rot: float, sc: float, win: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """``_template`` + its 'has structure' flag, memoised per (part, rotation, scale)."""
        k = ("tmpl", *key, round(rot, 3), round(sc, 3))
        if k not in self.cache:
            tmpl, tfull, tband = self._template(m, c, rot, sc, win)
            self.cache[k] = (tmpl, tfull, tband, bool(tmpl.std() >= 1e-4))
        return self.cache[k]

    # ------------------------------------------------------------ helpers
    def _template(
        self, m: np.ndarray, c: tuple[float, float], rot: float, sc: float, win: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CAD orientation template rotated/scaled about ``c``, its footprint mask
        (+2 px) and a thin band around its outline (inner boundaries included)."""
        tx0, ty0, tx1, ty1 = win
        hh, ww = m.shape
        e = int(0.4 * max(tx1 - tx0, ty1 - ty0)) + 4
        x0, y0, x1, y1 = max(0, tx0 - e), max(0, ty0 - e), min(ww, tx1 + e), min(hh, ty1 + e)
        g = self.cad[y0:y1, x0:x1]
        mm = m[y0:y1, x0:x1].astype(np.uint8)
        if rot != 0.0 or sc != 1.0:
            R = cv2.getRotationMatrix2D((c[0] - x0, c[1] - y0), rot, sc)
            size = (x1 - x0, y1 - y0)
            g = cv2.warpAffine(g, R, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mm = cv2.warpAffine(mm, R, size, flags=cv2.INTER_NEAREST)
        o = _orient_field(g, self.cad_p99)
        band = cv2.morphologyEx(mm, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
        full = cv2.dilate(mm, np.ones((5, 5), np.uint8))
        sl = (slice(ty0 - y0, ty1 - y0), slice(tx0 - x0, tx1 - x0))
        return (np.ascontiguousarray(o[sl]), np.ascontiguousarray(full[sl]), np.ascontiguousarray(band[sl]))

    def _appearance(self, m: np.ndarray) -> np.ndarray:
        """Rotation-invariant appearance of the photo inside footprint ``m``.

        Four L1-normalised blocks (compared block-wise by ``peers.descriptor_distance``):
        brightness histogram (16 bins, on the CLAHE-equalised grey image), chroma
        histogram (a*b*, 4x4), gradient-magnitude histogram (8 bins, texture) and a
        radial brightness profile (8 rings from the centroid: a hole has a dark
        centre, a bolt head does not). Works for grey-scale photos too.
        """
        if m.sum() < 10:
            return np.zeros(DESC_LEN, np.float32)
        ys, xs = np.nonzero(m)
        grey = self.desc_grey[ys, xs].astype(np.float32)
        h_l = np.histogram(grey, bins=16, range=(0, 256))[0].astype(np.float32)
        ab = self.desc_lab[ys, xs, 1:].astype(np.float32)
        h_ab = np.histogram2d(ab[:, 0], ab[:, 1], bins=4, range=((0, 256), (0, 256)))[0].ravel().astype(np.float32)
        gm = self.real_grad[ys, xs]
        h_g = np.histogram(np.clip(gm, 0, 0.999), bins=8, range=(0, 1))[0].astype(np.float32)
        rr = np.hypot(ys - ys.mean(), xs - xs.mean())
        idx = np.minimum((rr / (rr.max() + 1e-6) * 8).astype(int), 7)
        prof = np.bincount(idx, weights=grey, minlength=8) / (np.bincount(idx, minlength=8) + 1e-6)
        prof = prof / (prof.sum() + 1e-6)
        return np.concatenate([h / max(1.0, float(h.sum())) for h in (h_l, h_ab, h_g)] + [prof]).astype(np.float32)

    # ------------------------------------------------------------ placement (Problem 2 prototype)
    FINE_SCALES: tuple[float, ...] = tuple(round(0.80 + 0.02 * i, 2) for i in range(21))  # 0.80 .. 1.20
    FINE_ROT_STEPS: tuple[float, ...] = (-5.0, 0.0, 5.0)

    def refine_pose(self, region: PartRegion, f: PartFeatures) -> tuple[float, float, float, float]:
        """Finer local pose for a part already found: (dx, dy) in full-res px with
        sub-pixel peak interpolation, relative scale (0.80..1.20, final step 0.02) and
        the outline NCC at that pose. Searches only +-4 work px around the coarse match."""
        m = self.work_mask(region)
        ckey = (region.stencil, region.name)  # cache key (CAD-side, per part)
        hh, ww = m.shape
        x, y, bw, bh = (int(round(v * self.s)) for v in region.bbox)
        bw, bh = max(bw, 1), max(bh, 1)
        pad = max(3, int(0.12 * max(bw, bh)))
        tx0, ty0 = max(0, x - pad), max(0, y - pad)
        tx1, ty1 = min(ww, x + bw + pad), min(hh, y + bh + pad)
        cdx, cdy = int(round(f.dx * self.s)), int(round(f.dy * self.s))
        rr = 4
        sx0, sy0 = max(0, tx0 + cdx - rr), max(0, ty0 + cdy - rr)
        sx1, sy1 = min(ww, tx1 + cdx + rr), min(hh, ty1 + cdy + rr)
        search = self.real_or[sy0:sy1, sx0:sx1]
        cx, cy = x + bw / 2.0, y + bh / 2.0
        best = (-2.0, float(cdx), float(cdy), 1.0)

        def try_pose(sc: float, rot: float) -> None:
            nonlocal best
            tmpl, _, tband, ok = self._template_cached(ckey, m, (cx, cy), rot, sc, (tx0, ty0, tx1, ty1))
            if not ok or tband.sum() < 12:
                return
            if search.shape[0] < tmpl.shape[0] or search.shape[1] < tmpl.shape[1]:
                return
            res = cv2.matchTemplate(
                search, tmpl, cv2.TM_CCOEFF_NORMED, mask=np.dstack([tband, tband]).astype(np.float32)
            )
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
            v = float(res[iy, ix])
            if v > best[0]:
                fx_, fy_ = _subpixel(res, iy, ix)
                best = (v, sx0 + ix + fx_ - tx0, sy0 + iy + fy_ - ty0, sc)

        # coarse-to-fine: scale in 0.04 steps at the coarse rotation, then +-0.02 and +-5 deg
        for sc in self.FINE_SCALES[::2]:
            try_pose(sc, f.rot_deg)
        sc0 = best[3]
        for sc in (sc0 - 0.02, sc0, sc0 + 0.02):
            for drot in self.FINE_ROT_STEPS:
                if (sc == sc0 and drot == 0.0) or not 0.79 < sc < 1.21:
                    continue
                try_pose(round(sc, 2), f.rot_deg + drot)
        ncc, dx, dy, sc = best
        return dx / self.s, dy / self.s, sc, ncc

    # ------------------------------------------------------------ main entry
    def compute(self, region: PartRegion, search_scale: float = 1.0) -> PartFeatures:
        """``search_scale`` widens the local search (used when global alignment is weak)."""
        m = self.work_mask(region)
        ckey = (region.stencil, region.name)  # cache key (CAD-side, per part)
        hh, ww = m.shape
        x, y, bw, bh = (int(round(v * self.s)) for v in region.bbox)
        bw, bh = max(bw, 1), max(bh, 1)
        large = float(np.hypot(bw, bh)) > 0.25 * float(np.hypot(hh, ww))
        pad = max(3, int(0.12 * max(bw, bh)))
        r = int(np.clip(0.22 * max(bw, bh), 6, 40) * search_scale)

        # template window (CAD) and search window (photo), clipped to the image
        tx0, ty0 = max(0, x - pad), max(0, y - pad)
        tx1, ty1 = min(ww, x + bw + pad), min(hh, y + bh + pad)
        sx0, sy0 = max(0, tx0 - r), max(0, ty0 - r)
        sx1, sy1 = min(ww, tx1 + r), min(hh, ty1 + r)
        search = self.real_or[sy0:sy1, sx0:sx1]
        oy, ox = ty0 - sy0, tx0 - sx0
        cx, cy = x + bw / 2.0, y + bh / 2.0

        # small parts (fasteners) can be spun about their axis or sit slightly
        # differently -> search rotation and scale; large parts only shift
        rots = (0.0,) if large else self.ROTATIONS
        scales = (1.0,) if large else self.SCALES
        best: dict[str, tuple[float, int, int, float, float]] = {}
        struct0 = -1.0
        for sc in scales:
            for rot in rots:
                tmpl, tfull, tband, ok = self._template_cached(ckey, m, (cx, cy), rot, sc, (tx0, ty0, tx1, ty1))
                if not ok or search.shape[0] < tmpl.shape[0] or search.shape[1] < tmpl.shape[1]:
                    continue
                for key, mk in (("full", tfull), ("outline", tband)):
                    if mk.sum() < 12:
                        continue
                    res = cv2.matchTemplate(
                        search, tmpl, cv2.TM_CCOEFF_NORMED, mask=np.dstack([mk, mk]).astype(np.float32)
                    )
                    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                    in_range = 0 <= oy < res.shape[0] and 0 <= ox < res.shape[1]
                    if key == "full" and rot == 0.0 and sc == 1.0 and in_range:
                        struct0 = float(res[oy, ox])
                    # prefer small shifts: mild penalty growing with distance from the aligned spot
                    yy, xx = np.mgrid[0 : res.shape[0], 0 : res.shape[1]]
                    scored = res - 0.05 * np.hypot(yy - oy, xx - ox) / max(r, 1)
                    iy, ix = np.unravel_index(int(np.argmax(scored)), scored.shape)
                    if key not in best or res[iy, ix] > best[key][0]:
                        best[key] = (float(res[iy, ix]), int(ix - ox), int(iy - oy), rot, sc)

        outline, bdx, bdy, brot, bsc = best.get("outline", (-1.0, 0, 0, 0.0, 1.0))
        struct = best.get("full", (-1.0,))[0]

        # photo appearance at the matched position (for the peer check)
        M = np.float32([[1, 0, bdx], [0, 1, bdy]])
        ms = cv2.warpAffine(m.astype(np.uint8), M, (ww, hh), flags=cv2.INTER_NEAREST) > 0
        descriptor = self._appearance(ms)

        return PartFeatures(
            outline=outline,
            struct=struct,
            struct_at_zero=struct0,
            dx=bdx / self.s,
            dy=bdy / self.s,
            rot_deg=brot,
            scale=bsc,
            size_px=float(np.hypot(bw, bh)) / self.s,
            large=large,
            work_area=int(m.sum()),
            descriptor=descriptor,
        )
