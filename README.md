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

Since the upgrade, every PRESENT part also gets a **placement check** (a working prototype for
Problem 2): **OK**, **MISPLACED**, **WRONG_SIZE** or **UNCERTAIN**, with the residual offset in px
(and mm where the case has a scale reference) and a size ratio. See [Problem 2 prototype](#problem-2-prototype-placement-check).

![TestCase2 report](results/testcase2/BG_00_report.png)

*TestCase2: the two top plate bolts are missing in the photo (red); everything else is found (green).*

---

## 1. Problem (from the assignment e-mail)

* **Problem 1 (working code):** identify whether each part listed in the JSON is present or absent in the
  real image; highlight parts present in the real and CAD image, and parts absent in the real image.
* **Problem 2 (design):** high-level architecture for also checking that present parts are at the
  correct location / dimensions. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**. A 2-D,
  single-view prototype of it now runs in the pipeline (`partcheck/placement.py`).

Data used:
* `data/main`: the front view, with the original photo and three edited test photos.
* `data/testcase2`: the plate side view.

Both come exactly as provided in the assignment Drive folder.

## 2. Approach

Options considered:

| Option | Accuracy | Speed (CPU) | Data needed | Risk for this deadline |
|---|---|---|---|---|
| **A. Classical CV guided by the mask (chosen):** register CAD→photo, then per-part shape + peer checks | good for rigid parts in a known view | ~5–6 s per 12 MP photo | **none** | low |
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
    D --> L[placement.py<br/>PRESENT parts: residual offset,<br/>size ratio -> OK / MISPLACED /<br/>WRONG_SIZE / UNCERTAIN]
    L --> O[visualize.py + main.py<br/>report PNG, overlays, JSON]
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
     radial brightness profile. The photo is median-filtered (5 px) for this descriptor only: grey
     metal sits on a chroma-bin edge, and noise or JPEG otherwise flips pixels between bins.
   * Compare each part against the best-matching half of its group.
   * An empty hole or a painted patch has the right outline but is the odd one out.
6. **Decide** (`decide.py`). `presence = min(shape, peer)`:
   * ≥ 0.35 → PRESENT
   * ≤ 0.15 → ABSENT
   * otherwise UNCERTAIN.

   If the photo cannot be registered, every part is UNCERTAIN.
7. **Placement** (`placement.py`, Problem 2 prototype). For each PRESENT part, refine the pose
   (scale 0.80–1.20, ±5°, sub-pixel), remove the misregistration that all parts share with a robust
   affine fit, and judge the residual offset and the size ratio against the case's tolerances.
   Details and limits in [Problem 2 prototype](#problem-2-prototype-placement-check).

CAD-side work (render pyramid for ECC, part masks, outline templates) depends only on the CAD, so it
is computed once per case and reused for every photo.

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
* `pytest`: 77 unit, edge-case and end-to-end tests.
* `scripts/evaluate.py`: metrics on three sets → `results/metrics.json` and `results/failures/`
  (about 12 min).
* `scripts/check_claims.py`: verifies that the README numbers equal `results/metrics.json`.
* `scripts/make_index.py`: one static HTML page of all results → `results/index.html` (open it in a
  browser; no server).

With `make`: `make run`, `make test`, `make lint`, `make eval`, `make claims`, `make demo`.

Docker (CPU): `docker build -t cad-part-inspector .`, then
`docker run --rm -v "${PWD}/results:/app/results" cad-part-inspector`.
*The image is built and run in CI on every push (`.github/workflows/ci.yml`): the container must find
both missing TestCase2 bolts, and a bad input must exit with code 2. The same workflow runs ruff, the
tests and the claims check.*

**Outputs per photo** (`results/<case>/`):

| File | Contents |
|---|---|
| `<photo>_report.png` | the screenshot to submit: CAD and photo side by side, numbered and colour-coded, table of all parts |
| `<photo>_overlay_real.jpg` / `_overlay_cad.jpg` | full-resolution overlays |
| `<photo>_result.json` | per part: status, confidence, presence/shape/peer scores, reason, offset in px, all raw features, `placement` (status, residual px/mm, size ratio, reason); the alignment homography; parts not visible in this view; warnings |
| `case_summary.json` | all photos of the case |
| `results/index.html` | (from `make demo`) every report, per-part tables and the failure gallery on one page |

**Exit codes:** `0` ok, `2` input error (clear message), `1` unexpected error (traceback printed).

## 4. Results

Labels: hand-made by visual inspection, see [docs/LABELLING.md](docs/LABELLING.md).
* **Provided photos:** 64 part judgements over 5 photos, 9 of them missing parts. The thresholds were
  chosen while looking at these photos, so treat that row as a *calibration* score.
* **Synthetic v1:** generated after the thresholds were fixed. Each provided photo gets 9
  photometric/geometric perturbations, background clutter, and 2 digital part removals (inpainting).
  It was held out for the first submission; its failures were then inspected while planning the
  upgrades, so it is no longer called held out.
* **Synthetic v2 (held out for the upgrades):** generated before any upgrade was measured, with a
  different seed (2027) and *randomised* strengths: gamma, noise, JPEG quality, blur, grey + noise,
  rotation + scale, shift, uneven light (random direction), background clutter, and 3 removals per
  photo (plain, + noise, + JPEG). Every upgrade decision was measured on it; nothing was tuned on it.

Positive class = ABSENT. "Coverage" is the share of parts that got a PRESENT/ABSENT call rather
than UNCERTAIN.

<!-- METRICS:BEGIN -->

| Set | Images | Parts judged | Missing parts | Coverage (decided) | Accuracy on decided | ABSENT precision | ABSENT recall | Missing parts caught or flagged | Missing parts called PRESENT | False alarms (present called ABSENT) |
|---|---|---|---|---|---|---|---|---|---|---|
| Provided photos (calibration set) | 5 | 64 | 9 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 |
| Synthetic v1 (held out at first; inspected during the upgrade work) | 60 | 768 | 121 | 99.3% | 99.3% | 100.0% | 94.2% | 95.9% | 5 | 0 |
| Synthetic v2 (new held-out set, seed 2027; never tuned on) | 60 | 768 | 124 | 97.3% | 98.3% | 99.1% | 85.5% | 90.3% | 12 | 1 |

Synthetic v2 by variant family (5 photos each):

| Variant | Parts | Missing | Coverage | Accuracy on decided | ABSENT recall | Missed (called PRESENT) | False alarms |
|---|---|---|---|---|---|---|---|
| background_clutter | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| blur | 64 | 9 | 98.4% | 100.0% | 100.0% | 0 | 0 |
| gamma | 64 | 9 | 100.0% | 98.4% | 88.9% | 1 | 0 |
| grey+noise | 64 | 9 | 100.0% | 95.3% | 66.7% | 3 | 0 |
| jpeg | 64 | 9 | 98.4% | 95.2% | 66.7% | 3 | 0 |
| noise | 64 | 9 | 98.4% | 100.0% | 88.9% | 0 | 0 |
| removed | 64 | 14 | 98.4% | 98.4% | 92.9% | 0 | 1 |
| removed+jpeg | 64 | 14 | 98.4% | 96.8% | 85.7% | 2 | 0 |
| removed+noise | 64 | 15 | 100.0% | 95.3% | 80.0% | 3 | 0 |
| rotate | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| shift | 64 | 9 | 98.4% | 100.0% | 100.0% | 0 | 0 |
| uneven_light | 64 | 9 | 76.6% | 100.0% | 55.6% | 0 | 0 |

Synthetic v1 by variant (each on all 5 provided photos):

| Variant | Parts | Missing | Coverage | Accuracy on decided | ABSENT recall | Missed (called PRESENT) | False alarms |
|---|---|---|---|---|---|---|---|
| background_clutter | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| blur_sigma3 | 64 | 9 | 98.4% | 100.0% | 100.0% | 0 | 0 |
| bright_gamma0.55 | 64 | 9 | 98.4% | 98.4% | 88.9% | 1 | 0 |
| dark_gamma1.8 | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| greyscale | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| jpeg_q25 | 64 | 9 | 96.9% | 96.8% | 66.7% | 2 | 0 |
| noise_sigma12 | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| part_removed_inpainting | 128 | 31 | 99.2% | 98.4% | 90.3% | 2 | 0 |
| rotate3_scale0.95 | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| shift_60_-40px | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |
| uneven_light | 64 | 9 | 100.0% | 100.0% | 100.0% | 0 | 0 |

Placement check (Problem 2 prototype), on truly present parts that got a placement status. The only displaced parts are the bolt washer and nut moved in `BG_00_TestImage2` (labels.json `displaced`), and they stay displaced in every synthetic variant of that photo; a MISPLACED / WRONG_SIZE on any other part is a false flag:

| Set | Parts checked | Displaced parts checked | Displaced → MISPLACED | Displaced → UNCERTAIN | In-place parts checked | False flags | False-flag rate | Photos with a false flag |
|---|---|---|---|---|---|---|---|---|
| Provided photos | 49 | 2 | 2 | 0 | 47 | 0 | 0.0% | 0 of 5 |
| Synthetic v1 | 572 | 24 | 17 | 7 | 548 | 7 | 1.3% | 2 of 60 |
| Synthetic v2 | 557 | 23 | 19 | 4 | 534 | 23 | 4.3% | 7 of 60 |

Placement flags on the provided photos:

* main / `BG_00.png`: `M8_nuts_3` → UNCERTAIN
* main / `BG_00_TestImage.png`: `M8_nuts_3` → UNCERTAIN
* main / `BG_00_TestImage2.png`: `large_washer_1` → MISPLACED
* main / `BG_00_TestImage2.png`: `M8_nuts_3` → UNCERTAIN
* main / `BG_00_TestImage2.png`: `hex nut style 1 gradeab_iso-7_BRep_1.021` → MISPLACED
* main / `BG_00_TestImage3.png`: `M8_nuts_3` → UNCERTAIN

Runtime per photo (analysis incl. placement check, CPU, 125 runs): mean **5.4 s**, median 5.03 s, max 24.4 s.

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

### Problem 2 prototype: placement check

A working 2-D, single-view prototype of the Problem 2 design ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)),
in `partcheck/placement.py`. For every PRESENT compact part:

1. **Refine the pose:** outline NCC over scale 0.80–1.20 and ±5° around the presence match, with a
   sub-pixel peak → the part's offset from where the homography puts it (full-resolution px) and its
   scale.
2. **Remove the shared error.** The homography is not perfect (the scene is not flat), so all
   offsets share a smooth error. It is fitted with an affine model over all checked parts, robustly
   (least median of squares over every triple, then Tukey-weighted least squares; deterministic).
   With 3–5 parts the median shift is used instead.
3. **Residual** = offset − model; **size ratio** = part scale ÷ median scale of the photo.
4. **Decide** against the case's tolerances `[ok, bad]`: WRONG_SIZE if the size is off by ≥ bad,
   MISPLACED if the residual is ≥ bad, OK if both are within ok, otherwise UNCERTAIN.

Tolerances come from an optional `placement.json` in the case folder; otherwise px defaults are used.
* `main`: no reliable scale reference, so position 15 / 18 px, size 15% / 30%.
* `testcase2`: `placement.json` uses an M8 bolt head (ISO 4017, 13 mm across flats) as scale
  reference, giving 0.1130 mm/px at the depth of the plate bolts. Position 1.7 / 2.0 mm, size 15% / 30%.

The tolerances were chosen by looking at the unmodified parts of the provided photos, so like the
presence thresholds they are a calibration.

Results on the provided photos (from `python scripts/readme_tables.py`):

| Case / photo | Placement checked | OK | UNCERTAIN | MISPLACED | WRONG_SIZE | Flagged parts (residual, size ratio) |
|---|---|---|---|---|---|---|
| main / `BG_00.png` | 12 | 11 | 1 | 0 | 0 | M8_nuts_3 UNCERTAIN (1.9 px, x1.247) |
| main / `BG_00_TestImage.png` | 10 | 9 | 1 | 0 | 0 | M8_nuts_3 UNCERTAIN (5.2 px, x1.221) |
| main / `BG_00_TestImage2.png` | 12 | 9 | 1 | 2 | 0 | large_washer_1 MISPLACED (19.1 px, x0.989); M8_nuts_3 UNCERTAIN (6.4 px, x1.242); nut 1.021 MISPLACED (19.1 px, x1.200) |
| main / `BG_00_TestImage3.png` | 11 | 10 | 1 | 0 | 0 | M8_nuts_3 UNCERTAIN (2.5 px, x1.261) |
| testcase2 / `BG_00.png` | 4 | 4 | 0 | 0 | 0 | none |

* **The moved bolt is found.** In `BG_00_TestImage2` (the top-right bolt was cut out and pasted back
  displaced) exactly its washer and nut are MISPLACED, both at 19.1 px in the committed results, just
  above the 18 px "bad" tolerance. The margin is thin, and the residuals move by about half a pixel
  between runs: a run in a fresh clone gave 19.6 px (washer) and 18.6 px (nut), with the same statuses. Among all other parts the largest residual is 13.8 px (`Bolts_M10_5` in TestCase2,
  = 1.56 mm, below the 1.7 mm "ok" tolerance).
* **`M8_nuts_3` is UNCERTAIN in every photo.** It sits on the side of the assembly, closer to the
  camera, so it looks 22–26% bigger than the CAD predicts. This is parallax, which a single homography
  cannot model.
* The report image marks MISPLACED / WRONG_SIZE parts with a magenta frame (parts whose frames overlap, like a nut and its washer, share one frame labelled with their table numbers) and lists the placement
  per part in the table; the result JSON has `placement` per part and a `placement_check` summary.

On the synthetic sets, the placement table in Results above scores the same check. The only displaced
parts are that bolt's washer and nut in every variant of `BG_00_TestImage2`, and every flag on
another part is a false flag. The false flags come in clusters (several parts in the same photo),
which points to the residual model failing for the whole photo; the exact cause is not established.
They also vary between runs. Three runs of the same pipeline code gave 16, 23 (the table above) and 20
false flags on v2, in 5, 7 and 6 photos; v1 gave 7 in 2 photos every time. The presence results were
identical in all three runs (the third in a fresh clone with a new venv). The likely reason is that
OpenCV's threaded registration changes the homography in the last digits, and some residuals sit
near a tolerance.

**Limits of the prototype:**
* It is 2-D: no camera calibration, no 6-DoF pose, so it is blind to parallax.
* In a sparse scene the 8-DoF homography can absorb part of a genuine move
  (`tests/test_placement.py::test_known_limit_homography_absorbs_part_of_a_move`).
* mm values are valid only at the depth of the reference part.
* There is one real displaced example.

### Failure cases

All presence failures are in the synthetic sets: 26 logged (wrong calls, plus missing parts flagged
UNCERTAIN). Each crop in `results/failures/` shows the photo (left) and the CAD render (right), with
the part outline in red.

| Failure | Where | What happens |
|---|---|---|
| Scribbled nut `…1.017` (TestImage3) called PRESENT | v1: bright gamma. v2: gamma 0.71, JPEG q31, grey + noise, removal + noise. Flagged UNCERTAIN under JPEG q25 (v1), noise and uneven light (v2) | The scribble keeps a roughly hex-shaped outline. Once lighting, noise or compression blurs it, it passes both the shape and the peer check. Arguably a labelling grey zone (defaced vs missing). |
| TestCase2 empty holes `Bolts_M8_1/2` called PRESENT | v1: JPEG q25. v2: JPEG q22, grey + noise, removal + noise, removal + JPEG | The hole rim matches the hex outline band weakly. Heavy compression or grey + noise flattens the appearance difference to the real bolts. The median filter fixed this for noise σ=12 and greyscale on v1, but not for these stronger cases. |
| Peer group with a missing majority | v1: `removed_Bolts_M8_4`; v2: `removed_Bolts_M8_4+noise`, `removed_Bolts_M8_3+jpeg` | 3 of the 4 M8 bolts are gone, so the "reference" half of the group is holes, and the holes look normal next to them. Known blind spot of the peer check; a fallback was tried and did not help. |
| The one false alarm (v2): `M8_nuts_3` called ABSENT | v2: `removed_…1.028` on TestImage3 | The inpainting of the removed neighbouring nut smeared the bolt shaft right next to `M8_nuts_3`; the nut itself is still there. |
| Missing part flagged UNCERTAIN (counts as caught) | v1: `removed_Bolts_M10_5`; v2: `removed_Bolts_M10_1`, uneven light on TestImage | The evidence sits in between, so it goes to a human. That is the intended behaviour. |

<p>
<img src="results/failures/synthetic_testcase2_BG_00_removed_Bolts_M8_4_Bolts_M8_2.jpg" width="420" alt="Empty hole called PRESENT when most of its peer group is missing">
<img src="results/failures/synthetic_v2_main_BG_00_TestImage3_removed_hex_nut_style_1_gradeab_iso-7_BRep_1.028_M8_nuts_3.jpg" width="420" alt="The one false alarm: nut next to an inpainted region called ABSENT">
</p>

*Left: an empty hole called PRESENT because 3 of its 4 peers are also missing. Right: the only false
alarm in any set. The nut is there, but the inpainting next to it smeared its surroundings.*

On the provided photos and on synthetic v1, no present part was ever called ABSENT. On v2 there is
one false alarm (above), caused by the synthetic removal, not by the photo itself.

## Changelog: upgrades after the first submission

The first submission is commit `860789b`. The upgrades were made on branch `upgrade` and merged after
all checks passed. Before measuring any of them, a **new held-out set, synthetic v2**, was generated
(different seed, randomised strengths, see Results). Upgrade decisions were measured on v2; synthetic
v1 had already been inspected, so it is reported but no longer called held out. The before/after
numbers below were measured when each change was made; the tables above are from the final code.

| # | Upgrade | Measured effect at the time | Tried and not kept |
|---|---|---|---|
| 1 | **CI + Docker verification**: GitHub Actions runs ruff, pytest and the claims check, then builds the Docker image and runs it on TestCase2 (must find both missing bolts; a bad input must exit 2). Badge at the top. | CI green on every push (GitHub Actions) | – |
| 2 | **Median filter (5 px) before the appearance descriptor** (`DESC_MEDIAN`) | v2: ABSENT recall 83.9% → 85.5%, missed 15 → 12, caught-or-flagged 87.9% → 90.3%, false alarms unchanged; provided photos unchanged (64/64) | a fallback for peer groups whose references disagree: missed 12 → 12 on v2, so reverted |
| 3 | **Problem 2 prototype: placement check** (`placement.py`), in the result JSON and the report image | TestImage2: the displaced bolt's washer and nut MISPLACED; no unmodified part above 13.8 px | RANSAC affine fit (random → replaced by deterministic LMedS + IRLS) |
| 4 | **Speed: CAD-side cache per case** (render pyramid, part masks, outline templates). Profiling: registration (ECC) took 54% of the time before (61% after), the per-part template work most of the rest. | `scripts/time_stages.py`, 3 interleaved rounds of 5 photos × 2 on the same laptop (on mains power), commit `3e19bc8` vs final: mean per photo 6.81 s → 6.00 s (−12%); per-part work 3.13 s → 2.33 s (−26%); registration unchanged at 3.67 s (caching the CAD pyramid saves no measurable time). Per-part decisions unchanged (test with tolerance, see BUG_HUNT #5). | looser ECC stopping on coarse levels: converged to a different homography (up to 90 px at the corners), so rejected |
| 5 | **Static HTML demo** (`make demo` → `results/index.html`) | – | – |

Three bugs were found and fixed on the way, each with a regression test:
[docs/BUG_HUNT.md](docs/BUG_HUNT.md) #5 (cache key shadowed), #6 (non-deterministic placement) and #7
(`placement.json` taken as a parts-JSON candidate).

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
* **The placement check is a 2-D prototype** (see its section above): no camera calibration, so
  parallax, homography absorption of part of a move in a sparse scene, mm only at the reference
  depth, and tolerances calibrated on one real displaced example.
* **Not bit-identical between runs.** OpenCV threads and SIMD change the last digits of some scores
  (the ECC homography by ~5e-5); decisions are far from those digits, and the parts where ties could
  flip a decision were made deterministic ([docs/BUG_HUNT.md](docs/BUG_HUNT.md) #6).
* **Speed:** about 5–6 s per 12 MP photo on CPU, which is fine for inspection but not for video.

## 6. Next steps

* Label 50–100 more photos and fit the two thresholds on a validation split instead of by inspection.
* Generate synthetic training renders from the CAD (masks for free) and train a small segmentation
  model; keep the current method as a fallback and for explanations.
* Support several viewpoints: 24 of 32 TestCase2 parts are hidden in the single view.
* Speed: ECC registration is now the largest cost; run parts in parallel and stop ECC earlier only
  where it provably converges to the same optimum (a looser criterion was tried and moved the result).
* Problem 2: calibrated camera plus 6-DoF pose, so the prototype's pixel residuals become true
  millimetres without parallax ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).
* The "group with a missing majority" blind spot of the peer check is still open.
* Placement: the synthetic false flags come in clusters (several parts in one photo). A photo-level
  rule (too many parts flagged → the photo's placement is UNCERTAIN) would likely remove most of them;
  it was found by looking at held-out failures, so it needs a new evaluation set before it is used.

## 7. Repository layout

```
main.py                 CLI entry point
partcheck/io.py         input discovery + validation
partcheck/mask.py       stencil cleaning, visible / hidden parts
partcheck/align.py      ECC homography CAD -> photo (+ fallbacks)
partcheck/features.py   outline NCC with shift/rotation/scale search, appearance descriptor
partcheck/peers.py      same-type peer consistency
partcheck/decide.py     PRESENT / ABSENT / UNCERTAIN + confidence + reason
partcheck/placement.py  Problem 2 prototype: residual offset + size ratio -> OK / MISPLACED / ...
partcheck/pipeline.py   end-to-end per photo (CAD-side cache per case)
partcheck/visualize.py  overlays and report image
scripts/evaluate.py     metrics on labelled + 2 synthetic sets, placement flags, failure crops
scripts/check_claims.py README numbers == results/metrics.json
scripts/readme_tables.py per-photo and placement tables from the result JSONs
scripts/make_index.py   static HTML page of all results (make demo)
scripts/make_hostile_inputs.py  bug-hunt input generator
tests/                  pytest suite (synthetic scenes + real end-to-end)
data/                   provided cases + labels.json (+ testcase2/placement.json tolerances)
.github/workflows/ci.yml lint, tests, claims check, docker build + run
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

**Upgrade phase (after the first submission, branch `upgrade`, merged after all checks passed)**
* I set the upgrade brief: the priority order and time boxes, a new held-out synthetic set with a
  different seed before measuring anything, "keep a change only if it helps without adding false
  alarms", tests for every upgrade, per-part results unchanged by the speed work, a code freeze, and
  every number in the docs taken from a command run on the final code.
* The AI (same tool) implemented the five upgrades, ran the measurements, decided by that rule which
  attempts to keep (the rejected ones are listed in the changelog), found and fixed the three bugs in
  [docs/BUG_HUNT.md](docs/BUG_HUNT.md) #5–#7, and updated these docs.
* I did not write the upgrade code by hand.

**How to verify that nothing is made up**
* `python scripts/evaluate.py` then `python scripts/check_claims.py`: the results block above is
  rendered from `results/metrics.json`, and the check fails if they differ.
* `python scripts/readme_tables.py` prints the per-photo and placement tables from the result JSONs.
* Every bug in `docs/BUG_HUNT.md` has a regression test in `tests/`.
