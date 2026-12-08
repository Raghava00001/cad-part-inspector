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
> parts. But I tuned the thresholds on those photos, so I call that calibration, not proof. On a
> held-out synthetic stress set of 60 images (lighting, blur, noise, JPEG, viewpoint jitter, clutter,
> inpainted removals) it never called a present part missing: precision 100%. It caught 89% of the
> missing parts outright, and 92% counting the ones flagged UNCERTAIN. It runs on CPU at about 9 s
> per 12 MP photo.
>
> **Limits.** The thresholds were set on the same 5 photos. Grey photos are weaker. A defaced part
> can still look present. For Problem 2 I designed a 6-DoF, calibrated-camera pipeline that turns
> these same per-part offsets into millimetres against tolerances."

(Numbers from `results/metrics.json`: real set 64/64, 9 missing parts. Synthetic set: 768 parts,
121 missing, 10 missed, 0 false alarms, 6 flagged UNCERTAIN. Mean runtime 9.38 s. If you re-run,
`python scripts/check_claims.py` tells you whether the README still matches.)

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
  it. Its numbers are reported separately.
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

All 13 logged failures are on the synthetic set. None of them is a false alarm: the errors are
misses, never "present part called missing".

The README and `results/failures/` show the crops.

**Q: What happens on a photo from a different viewpoint?**
ECC can't converge and the warp-plausibility check rejects it, so every part comes back UNCERTAIN
with a warning. That case was tested in the bug hunt (rotated 180°, noise, wrong aspect).

**Q: Runtime? How would you speed it up?**
About 9 s per 12 MP photo on a laptop CPU (mean 9.38 s over 65 runs). Most of it is ECC at three levels plus 36 template
matches per part. Options:
* Cache the CAD-side templates per assembly (they don't depend on the photo).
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
* Label 50–100 more photos and fit the thresholds properly.
* Synthetic training renders and a small segmentation model.
* Multi-view support for the 24 parts hidden in TestCase2.
* Cache templates; profile and parallelise.

## 4. Bugs found and how they were fixed (details in `docs/BUG_HUNT.md`)

1. **Anti-aliased mask ids → phantom visible parts.** Fixed with an opening plus a connected-component
   area filter.
2. **Grey photos fooled the peer check.** Fixed partially: a tint-independent descriptor and grey
   thresholds; one hole is still missed in grey.
3. **Unregisterable photo → confident ABSENT calls.** Now everything is UNCERTAIN with a warning.
4. **Unicode folder crashed on a cp1252 console.** Fixed with safe console encoding; the subprocess
   test reproduces the exact setup.

## 5. Decisions *you* made (say these in your own words)

* Classical CV instead of deep learning, given no labelled data and a CPU-only deadline.
* Three-way output with UNCERTAIN instead of forced binary answers.
* Labelling the left-edge nut (`…1.003`) as absent, and the scribbled bolt head as absent. Both are
  judgement calls, documented in `docs/LABELLING.md`.
* Reporting results on the provided photos as a *calibration* score, with a separate held-out
  synthetic set.
* Not tuning anything on the synthetic set.

## 6. Things to verify yourself before the interview

* Run `python -m pytest` and `python main.py --all data`, and open `results/*/…_report.png`.
* Open 2–3 failure crops in `results/failures/` and be ready to explain each one.
* Re-read `partcheck/decide.py` (about 100 lines): it is the whole decision logic.
