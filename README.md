# CAD Part Inspector — is every CAD part present in the real photo?

[![CI](https://github.com/Raghava00001/cad-part-inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/Raghava00001/cad-part-inspector/actions/workflows/ci.yml)

Take-home assignment for the **VizExperts AI Developer Intern** role, by CH. A S V Raghavendra Rao.

Given a CAD render (`FG_00.png`), its part-ID mask (`Mask_00_00.bmp`), a JSON mapping part names to
mask values, and one or more real photos (`BG_00*.png`), the tool reports for **every part in the
JSON**:

* **PRESENT**: visible in the CAD view and found in the photo
* **ABSENT**: visible in the CAD view but missing in the photo
* **UNCERTAIN**: evidence is in between, so a human should look. The tool never forces a guess.
* **not visible in this CAD view**: hidden behind other parts from this viewpoint, so it cannot be judged

Each call comes with a confidence value and a plain-English reason. Results are written as an
annotated report image (CAD and photo side by side, colour-coded), overlays and a JSON file.

![TestCase2 report](results/testcase2/BG_00_report.png)

*TestCase2: the two top plate bolts are missing in the photo (red); everything else is found (green).*

---

## 1. Problem (from the assignment e-mail)

* **Problem 1 (working code):** identify whether each part listed in the JSON is present or absent in the
  real image; highlight parts present in the real and CAD image, and parts absent in the real image.
* **Problem 2 (design):** high-level architecture for also checking that present parts are at the
  correct location / dimensions. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

Data used:
* `data/main`: the front view, with the original photo and three edited test photos.
* `data/testcase2`: the plate side view.

Both come exactly as provided in the assignment Drive folder.

## 2. Approach

Options considered:

| Option | Accuracy | Speed (CPU) | Data needed | Risk for this deadline |
|---|---|---|---|---|
| **A. Classical CV guided by the mask (chosen):** register CAD→photo, then per-part shape + peer checks | good for rigid parts in a known view | ~9 s per 12 MP photo | **none** | low |
| B. Pretrained embeddings (DINOv2/CLIP), CAD crop vs photo crop | hurt by the render↔photo domain gap (TestCase2 uses false colours) | slow on CPU | none | medium |
| C. Trained detector / segmenter (YOLO) | best long-term | fast | hundreds of labelled photos | high: we have 5 photos |

A was chosen because it needs no training data, runs on CPU and every decision can be explained.
B and C are the scale-up path in the Problem 2 architecture.

```mermaid
flowchart LR
    J[parts JSON] --> M
    K[Mask_00_00.bmp] --> M[mask.py<br/>clean anti-aliasing,<br/>visible parts]
    C[CAD render FG_00] --> A
    P[Photo BG_00*] --> V[io.py<br/>validate inputs] --> A[align.py<br/>ECC homography on<br/>gradient images]
    M --> F
    A --> F[features.py<br/>per part: outline NCC<br/>shift/rotation/scale search]
    F --> G[peers.py<br/>compare with same-type<br/>parts in the same photo]
    F --> D[decide.py<br/>fuzzy AND -> PRESENT /<br/>ABSENT / UNCERTAIN]
    G --> D
    D --> O[visualize.py + main.py<br/>report PNG, overlays, JSON]
```

1. **Validate inputs** (`io.py`). Missing, empty, corrupt, too large, too small, wrong-format or blank
   files and malformed JSON are rejected with a specific message and exit code 2. Both naming schemes
   are accepted: `FG_/Mask_/BG_` and `_CAD/_Mask/_Real/_PartNamesToPixelMap`.
2. **Clean the mask** (`mask.py`). The renderer anti-aliases borders, so stray ids appear as 1-px
   streaks. Each id gets a morphological opening plus a connected-component area filter. In TestCase2
   this reduces 22 raw ids to the 8 really visible parts.
3. **Register CAD → photo** (`align.py`). ECC homography, coarse to fine, computed on gradient
   magnitude because colours differ but edges coincide. Fallback chain: homography → affine →
   identity. A sanity check rejects implausible warps.
4. **Shape cue** (`features.py`). For each visible part:
   * Take a thin band around its CAD outline.
   * Compare the doubled-angle edge-orientation field (polarity-free) of the render and the photo
     with masked NCC.
   * Search ±22% shift, −30…+20° rotation (hex heads are spun arbitrarily) and 0.9–1.1 scale.
5. **Peer cue** (`peers.py`). Parts of the same type (e.g. the 4 `Bolts_M8_*`) should look alike *in
   the same photo*:
   * Compute a rotation-invariant appearance descriptor: grey, chroma and gradient histograms plus a
     radial brightness profile.
   * Compare each part against the best-matching half of its group.
   * An empty hole or a painted patch has the right outline but is the odd one out.
6. **Decide** (`decide.py`). `presence = min(shape, peer)`:
   * ≥ 0.35 → PRESENT
   * ≤ 0.15 → ABSENT
   * otherwise UNCERTAIN.

   If the photo cannot be registered, every part is UNCERTAIN.

## 3. How to run

Python 3.10+ on CPU. Windows PowerShell shown; on Linux/macOS use `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python main.py --all data
```

The last command runs every case under `data/` and writes `results/<case>/`. Other commands:

```powershell
.\.venv\Scripts\python main.py --case data/main --real data/main/BG_00_TestImage.png
```
```powershell
.\.venv\Scripts\python -m pytest
```
```powershell
.\.venv\Scripts\python scripts/evaluate.py
```
```powershell
.\.venv\Scripts\python scripts/check_claims.py
```

* `main.py --case … --real …`: one specific photo.
* `pytest`: 53 unit, edge-case and end-to-end tests.
* `scripts/evaluate.py`: metrics → `results/metrics.json` and `results/failures/` (about 10 min).
* `scripts/check_claims.py`: verifies that the README numbers equal `results/metrics.json`.

With `make`: `make run`, `make test`, `make lint`, `make eval`, `make claims`.

Docker (CPU): `docker build -t cad-part-inspector .`, then
`docker run --rm -v "${PWD}/results:/app/results" cad-part-inspector`.
*The image is built and run in CI on every push (`.github/workflows/ci.yml`): the container must find
both missing TestCase2 bolts, and a bad input must exit with code 2.*

**Outputs per photo** (`results/<case>/`):

| File | Contents |
|---|---|
| `<photo>_report.png` | the screenshot to submit: CAD and photo side by side, numbered and colour-coded, table of all parts |
| `<photo>_overlay_real.jpg` / `_overlay_cad.jpg` | full-resolution overlays |
| `<photo>_result.json` | per part: status, confidence, presence/shape/peer scores, reason, offset in px, all raw features; the alignment homography; parts not visible in this view; warnings |
| `case_summary.json` | all photos of the case |

**Exit codes:** `0` ok, `2` input error (clear message), `1` unexpected error (traceback printed).

## 4. Results

Labels: hand-made by visual inspection, see [docs/LABELLING.md](docs/LABELLING.md).
* **Provided photos:** 64 part judgements over 5 photos, 9 of them missing parts. The thresholds were
  chosen while looking at these photos, so treat that row as a *calibration* score.
* **Synthetic robustness set:** generated afterwards and never used for tuning. Each provided photo
  gets 9 photometric/geometric perturbations, background clutter, and 2 digital part removals
  (inpainting).

Positive class = ABSENT. "Coverage" is the share of parts that got a PRESENT/ABSENT call rather
than UNCERTAIN.

<!-- METRICS:BEGIN -->

| Set | Images | Parts judged | Missing parts | Coverage (decided) | Accuracy on decided | ABSENT precision | ABSENT recall | Missing parts caught or flagged | Missing parts called PRESENT | False alarms (present called ABSENT) |
|---|---|---|---|---|---|---|---|---|---|---|
| Provided photos (calibration set) | 5 | 64 | 9 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 |
| Synthetic robustness set (held out) | 60 | 768 | 121 | 99.2% | 98.7% | 100.0% | 89.3% | 91.7% | 10 | 0 |

Synthetic set by variant (each variant applied to all 5 provided photos):

| Variant | Parts | Missing | Coverage | Accuracy on decided | ABSENT recall | Missed (called PRESENT) | False alarms |
|---|---|---|---|---|---|---|---|
| background_clutter | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| blur_sigma3 | 64 | 9 | 98.4% | 100.0% | 100.0% | 0 | 0 |
| bright_gamma0.55 | 64 | 9 | 98.4% | 98.4% | 88.9% | 1 | 0 |
| dark_gamma1.8 | 64 | 9 | 98.4% | 100.0% | 88.9% | 0 | 0 |
| greyscale | 64 | 9 | 98.4% | 98.4% | 77.8% | 1 | 0 |
| jpeg_q25 | 64 | 9 | 98.4% | 95.2% | 66.7% | 3 | 0 |
| noise_sigma12 | 64 | 9 | 100.0% | 95.3% | 66.7% | 3 | 0 |
| part_removed_inpainting | 128 | 31 | 99.2% | 98.4% | 90.3% | 2 | 0 |
| rotate3_scale0.95 | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| shift_60_-40px | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| uneven_light | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |

Runtime per photo (analysis only, CPU, 65 runs): mean **9.38 s**, median 9.51 s, max 17.52 s.

<!-- METRICS:END -->

### Per-photo results on the provided data

| Case / photo | Parts judged | PRESENT | ABSENT | UNCERTAIN | Called ABSENT | Truly missing (labels) | Agree |
|---|---|---|---|---|---|---|---|
| main / `BG_00.png` | 14 | 13 | 1 | 0 | nut 1.003 | nut 1.003 | 14/14 |
| main / `BG_00_TestImage.png` | 14 | 11 | 3 | 0 | large_washer_1, nut 1.021, nut 1.003 | nut 1.003, nut 1.021, large_washer_1 | 14/14 |
| main / `BG_00_TestImage2.png` | 14 | 13 | 1 | 0 | nut 1.003 | nut 1.003 | 14/14 |
| main / `BG_00_TestImage3.png` | 14 | 12 | 2 | 0 | nut 1.017, nut 1.003 | nut 1.003, nut 1.017 | 14/14 |
| testcase2 / `BG_00.png` | 8 | 6 | 2 | 0 | Bolts_M8_2, Bolts_M8_1 | Bolts_M8_1, Bolts_M8_2 | 8/8 |

All 64 judgements agree with the labels, with no UNCERTAIN calls. "nut 1.0xx" stands for
`hex nut style 1 gradeab_iso-7_BRep_1.0xx`. Open the report images in `results/<case>/` to see each call.

### Position signal (input for Problem 2)

`BG_00_TestImage2` is the original photo with the top-right bolt cut out and pasted slightly
displaced. The tool still calls it PRESENT, which is correct for Problem 1. The per-part offset it
reports (the shift of the best outline match from the CAD position, in full-resolution pixels of the
4032×3024 frame) does pick out the moved part, though:

| Part | Offset in `BG_00` (px, x/y) | Offset in `BG_00_TestImage2` (px, x/y) | Change (px) |
|---|---|---|---|
| large_washer_1 | (-13, +18) | (-38, +13) | 25.7 |
| nut 1.021 | (-2, +8) | (-2, +30) | 22.6 |
| nut 1.019 | (-8, +13) | (-10, +15) | 3.5 |
| nut 1.018 | (+15, +0) | (+13, -2) | 3.5 |
| box | (+0, +5) | (+2, +2) | 3.5 |

The two parts of the moved bolt shift by ~23–26 px; everything else moves by ≤ 3.5 px. This is the
signal the Problem 2 design ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)) turns into millimetres and
tolerance decisions. Here it is only *reported*, not judged.

### Failure cases

All 13 logged cases are in the synthetic set. Each crop in `results/failures/` shows the photo
(left) and the CAD render (right), with the part outline in red.

| Failure | Variants | What happens |
|---|---|---|
| Scribbled nut `…1.017` (TestImage3) called PRESENT | bright gamma, noise σ=12, JPEG q25 (flagged UNCERTAIN under dark gamma) | The scribble keeps a roughly hex-shaped outline inside the washer. Once noise or compression blurs it, it passes both the shape and the peer check. Arguably a labelling grey zone (defaced vs missing). |
| TestCase2 empty holes `Bolts_M8_1/2` called PRESENT | noise σ=12, JPEG q25, greyscale (one hole flagged UNCERTAIN in grey) | The hole rim matches the hex outline band weakly, and noise flattens the appearance difference to the real bolts, so the peer check stops seeing the hole as the odd one out. |
| Peer group with a missing majority | `removed_Bolts_M8_4` | With M8_4 also inpainted away, 3 of the 4 M8 bolts are gone. The "reference" half of the group is then holes, and the remaining holes look normal next to them. This is the known blind spot of the peer check. |
| Missing part flagged UNCERTAIN (counts as caught) | `removed_Bolts_M10_5` | The inpainting left a faint ring, so the evidence sits in between. That is the intended behaviour. |

<p>
<img src="results/failures/synthetic_testcase2_BG_00_removed_Bolts_M8_4_Bolts_M8_2.jpg" width="420" alt="Empty hole called PRESENT when most of its peer group is missing">
<img src="results/failures/synthetic_main_BG_00_TestImage3_noise_sigma12_hex_nut_style_1_gradeab_iso-7_BRep_1.017.jpg" width="420" alt="Scribbled nut called PRESENT under noise">
</p>

*Left: an empty hole called PRESENT because 3 of its 4 peers are also missing. Right: the scribbled
nut called PRESENT under σ=12 noise.*

No part that is present was ever called ABSENT, on either set: errors are misses, not false alarms.

## 5. Limitations (honest list)

* **Thresholds were set on the provided photos.** With only 5 labelled photos, the numbers on them are a
  calibration score. The synthetic set is held out but synthetic: real lighting, reflections and
  camera changes can be harder than any perturbation here.
* **One viewpoint per case, a near-planar scene.** Registration is a single homography. A photo from a
  clearly different viewpoint is not registered, so every part comes back UNCERTAIN (by design,
  but not useful). Parts hidden in the CAD view (18 of 32 in main, 24 of 32 in TestCase2) cannot be
  judged at all.
* **The peer check needs ≥ 3 same-type parts and a present majority.** Unique parts (box, cover)
  rely on shape alone. If most of a group is missing, the references are holes themselves.
* **Defaced or painted-over parts can still look present** when enough of their outline survives
  (the TestImage3 scribble sits on the boundary).
* **Grey-scale photos are weaker**: the colour part of the peer descriptor is unavailable.
* **Present ≠ correctly placed.** A moved bolt is PRESENT; the offset is reported but not judged
  (that is Problem 2, see the position table above and `docs/ARCHITECTURE.md`).
* **Speed:** about 9 s per 12 MP photo on CPU, which is fine for inspection but not for video.

## 6. Next steps

* Label 50–100 more photos and fit the two thresholds on a validation split instead of by inspection.
* Generate synthetic training renders from the CAD (masks for free) and train a small segmentation
  model; keep the current method as a fallback and for explanations.
* Support several viewpoints: 24 of 32 TestCase2 parts are hidden in the single view.
* Speed: cache the CAD-side templates per assembly and run parts in parallel. Profile ECC.
* Problem 2: calibrated camera plus 6-DoF pose, so pixel offsets become millimetres
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

## 7. Repository layout

```
main.py                 CLI entry point
partcheck/io.py         input discovery + validation
partcheck/mask.py       stencil cleaning, visible / hidden parts
partcheck/align.py      ECC homography CAD -> photo (+ fallbacks)
partcheck/features.py   outline NCC with shift/rotation/scale search, appearance descriptor
partcheck/peers.py      same-type peer consistency
partcheck/decide.py     PRESENT / ABSENT / UNCERTAIN + confidence + reason
partcheck/pipeline.py   end-to-end per photo
partcheck/visualize.py  overlays and report image
scripts/evaluate.py     metrics on labelled + synthetic sets, failure crops
scripts/check_claims.py README numbers == results/metrics.json
scripts/make_hostile_inputs.py  bug-hunt input generator
tests/                  pytest suite (synthetic scenes + real end-to-end)
data/                   provided cases + labels.json
results/                reports, overlays, JSON, metrics, failure crops
docs/                   ARCHITECTURE (Problem 2), BUG_HUNT, LABELLING
```

## 8. AI assistance (honest statement)

This project was built in one working session with **Claude Code (Claude Opus 5.5)** as a pair
programmer. Being explicit about the split:

**What the AI did**
* Proposed the three candidate approaches and wrote most of the code, tests, scripts and docs.
* Ran the experiments (feature prototypes, threshold sweeps, the bug hunt) and reported the numbers.
* Wrote the first draft of the labels in `data/labels.json` from zoomed crops, with the reasoning in
  `docs/LABELLING.md`.

**What I (the candidate) did**
* Set the requirements and working rules before any code: CPU only, a three-way answer with UNCERTAIN
  instead of silent guesses, input validation that never crashes, every README number from a command
  that was actually run, failure cases shown honestly, a regression test per bug.
* Approved the classical approach (option A) and the labelling judgement calls (the left-edge nut
  `…1.003` and the scribbled bolt head in TestImage3 both count as absent).
* Reviewed the report images and failure crops, and re-ran the tests and the pipeline myself.

**How to verify that nothing is made up**
* `python scripts/evaluate.py` then `python scripts/check_claims.py`: the results block above is
  rendered from `results/metrics.json`, and the check fails if they differ.
* `python scripts/readme_tables.py` prints the per-photo and position tables from the result JSONs.
* Every bug in `docs/BUG_HUNT.md` has a regression test in `tests/`.
