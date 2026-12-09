# Defence guide: how to explain and defend this submission

Read this before the interview. Every number quoted here comes from `results/metrics.json` or the
result JSONs. If you re-run, check that they still match (`python scripts/check_claims.py`).

---

## 1. 60-second pitch

> "The task: given a CAD render, a part-ID mask, a JSON of part names and a real photo, say which
> parts are present.
>
> **First, I register the CAD view to the photo.** I use ECC, an intensity-correlation method, but
> on *gradient* images. Render and photo have different colours, but their edges are in the same
> places. That gives a homography, coarse to fine, in about 1–5 s.
>
> **Then, for every part that is visible in the mask, I ask two questions.**
> 1. *Shape:* is there an edge pattern shaped like this part's CAD outline at the expected place?
>    I use normalised cross-correlation of polarity-free edge orientations, searched over small
>    shifts, rotations and scales, because bolt heads are spun differently than in the CAD.
> 2. *Peers:* does it look like the other parts of the same type in the same photo? An empty hole
>    or a painted-over patch has the right outline but looks nothing like its sibling bolts.
>
> **The two cues combine with a fuzzy AND into PRESENT, ABSENT or UNCERTAIN.** UNCERTAIN means
> 'send to a human'; I never force a guess. If the photo can't be registered at all, everything is
> UNCERTAIN.
>
> **Results.** On the 5 provided photos all 64 part calls match my labels, including the 9 missing
> parts. But I tuned the thresholds on those photos, so I call that calibration, not proof. After the
> first submission I built a second synthetic set with a new seed *before* changing anything, and
> measured every upgrade on it. On that held-out set (60 images, 768 parts, 124 missing) it caught
> 85.5% of the missing parts outright and 90.3% counting UNCERTAIN, with 1 false alarm (an
> inpainting artefact smeared a nut). It runs on CPU at about 6 s per 12 MP photo.
>
> **Problem 2.** I designed a calibrated-camera, 6-DoF pipeline, and built a 2-D prototype of its
> core: per part, the offset left after removing the misregistration all parts share, plus a size
> ratio, judged against tolerances (in mm where a known part gives the scale). On the photo where a
> bolt was moved, it flags exactly that bolt's washer and nut as MISPLACED.
>
> **Limits.** Thresholds were set on the same 5 photos. Grey photos are weaker. A defaced part can
> still look present. The placement prototype has no camera model, so parallax and the homography
> limit it, and it has one real displaced example."

(Numbers from `results/metrics.json`; `python scripts/check_claims.py` tells you whether the README
still matches. Section 3b covers the upgrades.)

## 2. Core concepts you must be able to explain yourself

| Concept | One-line explanation | Where in code |
|---|---|---|
| **Homography** | 3×3 projective map between two views of a *plane*: 8 DoF, exact for planar scenes or pure camera rotation | `align.py` |
| **ECC** (Enhanced Correlation Coefficient) | finds the warp maximising zero-mean normalised correlation between two images; iterative (Gauss–Newton-like), invariant to brightness/contrast changes | `cv2.findTransformECC` |
| **Coarse-to-fine** | solve at low resolution first (big basin of convergence), refine at higher resolution | `estimate_alignment` levels |
| **Why gradients, not pixels** | render is blue/pink, photo is grey: intensities are unrelated, but edges coincide | `gradient_magnitude` |
| **NCC / template matching** | slide the template, compute normalised correlation; invariant to gain and offset; `TM_CCOEFF_NORMED` with a mask | `features.py` |
| **Doubled-angle orientation** | represent an edge by (cos 2θ, sin 2θ)·magnitude, so dark→light and light→dark edges match (polarity flips between render and photo) | `_orient_field` |
| **Outline band** | match only a thin band around the CAD outline. A hole (smaller circle) does not light up the band; an object with the right boundary does | `_template` |
| **Rotation / scale search** | hex heads repeat every 60°, so testing −30…+20° covers any spin; scale 0.9–1.1 absorbs size and perspective errors | `ROTATIONS`, `SCALES` |
| **CLAHE** | contrast-limited adaptive histogram equalisation: local contrast normalisation, robust to uneven light | `_gray` |
| **Bhattacharyya distance** | distance between two histograms: 1 − Σ√(pᵢqᵢ) | `peers.hist_distance` |
| **Peer oddness ratio** | median distance to the best-matching same-type parts ÷ the spread among those references; about 1 is normal, ≥ 2.2 is odd | `peers.py` |
| **Fuzzy AND** | presence = min(shape score, peer score); both must hold | `decide.py` |
| **Morphological opening** | erosion then dilation: removes thin anti-aliasing streaks from the mask | `mask.py` |
| **Median filter** | replaces each pixel by the median of its neighbourhood: removes salt-and-pepper / JPEG noise but keeps edges | `features.DESC_MEDIAN` |
| **Least median of squares (LMedS)** | fit the model that minimises the *median* squared error: up to half the points can be outliers | `placement._robust_affine` |
| **IRLS with Tukey weights** | re-fit by weighted least squares, weights ~0 for points far from the fit; smooth, so tiny input changes do not flip the result | `placement._robust_affine` |
| **Residual offset** | part offset minus the smooth error shared by all parts; what is left is the part's own displacement | `placement.assess_placement` |
| **Precision / recall** (positive = ABSENT) | precision = of the parts I called missing, how many really were; recall = of the missing parts, how many I caught | `evaluate.py` |

## 3. Likely interview questions, with answers

**Q: Why not train a detector (YOLO)?**
No labelled data: 5 photos, 9 missing-part instances. A detector needs hundreds of annotated images.
The classical method needs zero training data, runs on CPU and every decision is explainable. The
scale-up path is in `docs/ARCHITECTURE.md`: render synthetic training data from the CAD
(free masks), fine-tune on a few real photos.

**Q: Why not compare the photo directly to the CAD render?**
Colours and materials are unrelated: false colours in TestCase2, dark metal vs bright zinc in main.
Only geometry transfers, so the CAD is used for shape only. Appearance is compared photo-to-photo
(peers).

**Q: What does the peer check assume? When does it fail?**
* It assumes at least 3 visible parts of the same type and similar size, and that the better half of
  them (by shape score) are really present.
* It fails if most of a group is missing. Then the references themselves are holes; the shape cue
  still catches flat painted-over cases, but not holes.
* It also cannot help unique parts (box, cover): those rely on shape only.

**Q: Why a homography if the object is 3-D?**
The front face is planar and the camera is far away compared with the depth of the bolts, so the
parallax is a few pixels. The local search (±22% of part size) absorbs the rest. For metric
measurements (Problem 2) I would switch to a 6-DoF pose; see the architecture doc.

**Q: How did you choose the thresholds? Isn't that overfitting?**
* I set them by looking at the 5 provided photos, and I say so in the README; those numbers are a
  calibration score.
* To check generalisation I built a synthetic set *after* fixing the thresholds and never tuned on
  it. Its numbers are reported separately. After I had looked at its failures, I built a second one
  (v2, new seed) before measuring any upgrade.
* With more labelled photos I would fit the thresholds on a validation split, for example a
  logistic regression on the two scores.

**Q: What does UNCERTAIN mean operationally?**
"A human should look." It is not a failure. In a production line, a missing part that gets flagged
is still caught. I report "missing parts caught or flagged" separately from strict recall.

**Q: What are the failure cases?**
* **Scribbled-over bolt head (TestImage3):** the washer ring and part of the hex outline survive, and
  its oddness sits right at the boundary.
* **Noise / JPEG / grey on TestCase2:** the empty holes can pass as bolts once the appearance
  difference is washed out.
* **Most of a peer group missing** (3 of 4 M8 bolts removed): the references are holes themselves.

All 26 logged failures are on the synthetic sets (v1 and v2). Only one is a false alarm: on v2, a
nut next to an inpainted (digitally removed) neighbour was called ABSENT because the inpainting
smeared its surroundings. Everything else is a miss or a missing part flagged UNCERTAIN.

The README and `results/failures/` show the crops.

**Q: What happens on a photo from a different viewpoint?**
ECC can't converge and the warp-plausibility check rejects it, so every part comes back UNCERTAIN
with a warning. That case was tested in the bug hunt (rotated 180°, noise, wrong aspect).

**Q: Runtime? How would you speed it up?**
About 5–6 s per 12 MP photo on a laptop CPU, including the placement check (evaluation: mean 5.4 s
over 125 runs; `scripts/time_stages.py`: 6.0 s). ECC registration is about 60% of it; the rest is
template matching per part. Done: the CAD-side work (templates, masks) is cached per case, which cut
the per-part work by 26% (3.13 → 2.33 s). Further options:
* Run parts in parallel.
* Reduce the working scale for big parts.
* Stop the rotation search early once a good match is found.

**Q: How would you check position / dimensions (Problem 2)?**
Calibrated camera plus fixture markers gives a 6-DoF pose via PnP, refined by render-and-compare.
Then render depth so pixel offsets become millimetres. Then per-part local pose and sub-pixel
primitive fitting (hex across-flats, hole Ø). Then compare with CAD tolerances, including a
measurement-uncertainty term: PASS / FAIL / REVIEW. Today's code already outputs per-part
`offset_px`, `rot_deg` and `scale`.

**Q: What would you do with one more week?**
* Label 50–100 more photos and fit the thresholds properly, including real displaced parts for the
  placement check.
* Synthetic training renders and a small segmentation model.
* Multi-view support for the 24 parts hidden in TestCase2.
* Calibrated camera + 6-DoF pose for the placement check (removes parallax).
* Parallelise the per-part work; ECC is now the main cost.

## 3b. Questions about the upgrades (after the first submission)

**Q: You evaluated on synthetic v1 and then changed the method. Isn't v1 contaminated now?**
Yes. That is why there is a second set, synthetic v2, built with a different seed (2027) and with
randomised perturbation strengths, before any upgrade was measured. Upgrade decisions were measured
on v2 and reported separately; v1 is still reported, but labelled "inspected". The 5 real photos
stay a calibration set.

**Q: Why a median filter, of all things?**
The colour part of the peer descriptor bins a\*/b\* chroma. Grey metal sits right at a\*≈b\*≈128,
on a bin edge, so pixel noise or JPEG blocks flip pixels between bins at random, and an empty hole
then looks no more "odd" than a noisy bolt. A 5 px median removes that noise but keeps edges. It
is applied only to the descriptor images, not to the outline matching. I measured the chroma-block
change under noise before and after (`test_descriptor_chroma_is_stable_under_noise`).

**Q: You listed "group with a missing majority" as a known miss. Did you fix it?**
I implemented a fallback for groups whose reference parts disagree with each other, and measured it
on v2: missed parts stayed at 12, so it caught nothing new. The rule was "keep a change only if it
helps", so I reverted it. It is still a known limit.

**Q: How does the placement check work?**
1. For every PRESENT part, refine its pose: outline NCC over scales 0.80–1.20 and ±5°, with a
   sub-pixel peak. That gives the offset of the part from where the homography put it, and its scale.
2. The global homography is not perfect (the scene is not flat), so the offsets share a smooth error.
   I fit that error with an affine model over all parts (≥ 6 parts), robustly: least-median-of-squares
   over every triple of parts, then Tukey-weighted least squares. With 3–5 parts I use the median
   shift instead.
3. Residual = offset minus the model. Size ratio = part scale ÷ median scale.
4. WRONG_SIZE if the size ratio is off by ≥ the "bad" tolerance, MISPLACED if the residual is ≥ the
   "bad" position tolerance, OK if both are within the "ok" tolerances, UNCERTAIN in between.
5. If the case has a scale reference (TestCase2: an M8 bolt head is 13 mm across flats), the
   tolerances and the residual are in mm.

**Q: Why least median of squares and not RANSAC?**
RANSAC is random; with ~14 parts I can afford to try every triple, which is deterministic. LMedS
alone still flipped between near-tied triples when the homography changed in the 5th decimal, so
I added an IRLS refinement that is a smooth function of the data. (BUG_HUNT #6.)

**Q: What can the placement prototype not do?**
* It measures in the image plane only. A part at a different depth (the `M8_nuts_3` on the side is
  closer to the camera) shows parallax and comes out UNCERTAIN in every photo.
* The homography has 8 degrees of freedom; in a sparse scene it can absorb part of a real move.
  A synthetic test documents this (`test_known_limit_homography_absorbs_part_of_a_move`).
* There is one real displaced example (TestImage2). The tolerances were chosen by looking at the
  unmodified parts, so the margin is thin and the numbers are a calibration, not a validation. (The
  moved nut measured 19.1 px in the committed run and 18.6 px in a fresh-clone run; "bad" is 18 px.)
* mm values hold only at the depth of the reference part.

**Q: Does the placement check raise false alarms?**
On the provided photos, no: 0 false flags, and the moved bolt's two parts are both MISPLACED. On
the synthetic sets, yes, a few, and they come in clusters: several parts in one photo at once
(see the README placement table for the counts). That pattern points to the residual model failing for
the whole photo (it happened under strong gamma changes, a large shift and some part removals),
rather than single parts being mis-measured; I have not proven the exact cause. A photo-level rule ("more than two parts flagged → the photo's placement is
UNCERTAIN") would probably remove most of them, but I found it by looking at the held-out failures,
so I did not apply it; it is listed as a next step.

**Q: How do you know the caching (upgrade 4) did not change results?**
It caches only CAD-side work, which depends on the CAD and the part, never on the photo. The
evaluation numbers before and after were compared, and there are two tests: same statuses with
scores within 1e-3 (OpenCV's SIMD reductions differ in the last digit between calls, so exact
equality is not reachable), and a structural test that the cache keys carry the part name. That
second test exists because the first version had a real bug: a shadowed variable made parts share
templates (BUG_HUNT #5).

**Q: Why are the results not bit-identical between runs?**
OpenCV uses threads and SIMD, and floating-point sums in a different order differ in the last
digits. The ECC homography differs by ~5e-5 between processes. Decisions are made far from those
digits, and the parts of the code where a tie could flip a decision (affine fit, fine scale
search) were made deterministic.

## 4. Bugs found and how they were fixed (details in `docs/BUG_HUNT.md`)

1. **Anti-aliased mask ids → phantom visible parts.** Fixed with an opening plus a connected-component
   area filter.
2. **Grey photos fooled the peer check.** Fixed partially: a tint-independent descriptor and grey
   thresholds; one hole is still missed in grey.
3. **Unregisterable photo → confident ABSENT calls.** Now everything is UNCERTAIN with a warning.
4. **Unicode folder crashed on a cp1252 console.** Fixed with safe console encoding; the subprocess
   test reproduces the exact setup.
5. **Cache key shadowed by a loop variable** (upgrade 4): parts were matched with each other's
   templates. Renamed; a structural test checks the keys.
6. **Placement not deterministic** (upgrade 3): RANSAC randomness, near-ties, threaded template
   matching. Exhaustive LMedS + IRLS, single-threaded refinement. (Placement flags on synthetic
   photos still vary a little between runs; the README reports this.)
7. **`placement.json` taken as a parts-JSON candidate** (final run): discovery now skips it.

## 5. Decisions *you* made (say these in your own words)

* Classical CV instead of deep learning, given no labelled data and a CPU-only deadline.
* Three-way output with UNCERTAIN instead of forced binary answers.
* Labelling the left-edge nut (`…1.003`) as absent, and the scribbled bolt head as absent. Both are
  judgement calls, documented in `docs/LABELLING.md`.
* Reporting results on the provided photos as a *calibration* score, with a separate held-out
  synthetic set.
* Not tuning anything on the synthetic set; when v1 had been looked at, building v2 before measuring
  the upgrades.
* Dropping changes that did not help (peer fallback, looser ECC), and reporting them.
* Reporting the placement check's false flags instead of adding a rule found by looking at them.

## 6. Things to verify yourself before the interview

* Run `python -m pytest` and `python main.py --all data`, and open `results/*/…_report.png`.
* Open 2–3 failure crops in `results/failures/` and be ready to explain each one.
* Re-read `partcheck/decide.py` (about 100 lines): it is the whole decision logic.
* Re-read `partcheck/placement.py` `assess_placement` and `_robust_affine`: the placement logic.
* Open `results/index.html` (after `make demo`) and the TestImage2 report: the MISPLACED frames.
