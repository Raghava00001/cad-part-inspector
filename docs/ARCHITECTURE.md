# Problem Statement 2 — Architecture for position and dimension verification

> *"Devise a high-level architecture in case we also want to know if the parts present are at the correct
> location or correct dimensions compared to the CAD image."*

This is a design, not shipped code. Section 5 says exactly which pieces the Problem 1 code already
provides, and Section 6 lists what is assumed but not yet built.

---

## 1. What changes when we go from "present?" to "correct?"

| Question | Problem 1 (built) | Problem 2 (this design) |
|---|---|---|
| Output per part | PRESENT / ABSENT / UNCERTAIN | + position error, orientation error, size error, **PASS / FAIL / REVIEW** against a tolerance |
| Units | pixels / scores | **millimetres and degrees** (pixels mean nothing to a QA engineer) |
| Geometry | 2-D homography (one plane) | **3-D pose** of the assembly (6 DoF) plus per-part refinement |
| Error budget | thresholds on scores | explicit measurement uncertainty: FAIL only if deviation > tolerance + k·σ |

Two consequences drive the design:
1. **Pixels need a scale.** Measuring millimetres needs a calibrated camera (intrinsics + lens
   distortion) and the depth of each part, which comes from the CAD pose or a depth sensor.
2. **A homography is only exact for one plane.** Parts sit at different depths (washer → nut → bolt
   tip), so a real offset and a parallax effect look the same in 2-D. We need the 6-DoF pose of
   the assembly and must render the CAD at that pose.

## 2. Pipeline

```mermaid
flowchart LR
    subgraph Capture
        A[Calibrated camera<br/>K, distortion] --> B[Photo]
        F[Fixture with ArUco/AprilTag<br/>markers - known size] --> B
        D[(Optional depth / 2nd view)] --> B
    end
    subgraph CAD side
        C[(CAD assembly<br/>mesh + part tree + PMI tolerances)]
    end
    B --> P1[1. Global 6-DoF pose<br/>markers -> PnP, refined by<br/>render-and-compare on edges]
    C --> P1
    P1 --> R[2. Render at that pose:<br/>part-ID mask + depth + normals]
    R --> S[3. Presence check<br/>= Problem 1 module]
    S -->|present parts| L[4. Per-part local pose refinement<br/>edge/contour fit, 2-D -> 3-D]
    R --> L
    L --> M[5. Metrology<br/>sub-pixel feature fitting:<br/>hex across-flats, hole Ø, edge lengths]
    M --> T[6. Tolerance engine<br/>deviation vs PMI tolerance<br/>+ uncertainty budget]
    C --> T
    T --> O[Report: per part<br/>PASS / FAIL / REVIEW<br/>overlay + JSON + audit log]
    O --> H[Human review queue<br/>for REVIEW / UNCERTAIN]
    H --> DS[(Labelled data store)] --> ML[Retrain learned components]
    ML -.-> S
    ML -.-> L
```

### Step by step

1. **Global pose (assembly → camera).**
   * Coarse: markers of known size on the fixture → `solvePnP` + RANSAC gives rotation R and
     translation t in millimetres. Without markers: 2-D–3-D correspondences from learned keypoints
     (PVNet / YOLO-pose style, trained on synthetic renders).
   * Fine: *render-and-compare*. Render the CAD's edges at (R, t) and refine the pose to maximise
     edge agreement with the photo. This is the 6-DoF version of the ECC-on-gradients alignment
     that Problem 1 already uses in 2-D.
2. **Render at the estimated pose** (Open3D / pyrender / Blender in headless mode): part-ID mask (like the
   `Mask_00_00.bmp` we were given), per-pixel depth, normals. The depth map turns a pixel offset into
   millimetres: `Δmm ≈ Δpx · Z / f`.
3. **Presence check.** The Problem 1 module runs unchanged on the freshly rendered mask. Parts that are
   ABSENT or UNCERTAIN skip metrology.
4. **Per-part local pose.** For each present part, refine its own pose around the nominal one.
   * In 2-D this is what Problem 1 already does: search shift, in-plane rotation and scale.
   * In 3-D: contour/edge ICP against the part's CAD silhouette, or point-to-plane ICP on a depth image.

   The output is the part's displacement (mm), tilt or spin (°) and apparent scale.
5. **Metrology.** Fit primitives to sub-pixel edges inside the part's region: hexagon (across-flats,
   across-corners), circle (hole or washer diameter), line pairs (plate width). Compare each fitted
   value with the nominal from CAD. Scale from step 1 and depth from step 2 convert pixels to millimetres.
6. **Tolerance engine.** Tolerances come from the CAD PMI/GD&T or from a per-part tolerance table. The
   decision includes uncertainty:
   * `PASS` if |dev| + k·σ ≤ tol
   * `FAIL` if |dev| − k·σ > tol
   * `REVIEW` otherwise

   σ combines calibration error, pose error and edge-localisation error, propagated per part, so
   we never report FAIL on a deviation smaller than our own measurement noise.
7. **Report and feedback.** Overlay with error vectors, a JSON per part, and an audit log (image hash,
   model version, calibration ID). REVIEW and UNCERTAIN cases go to a human queue. Their labels feed
   retraining.

## 3. Where learning fits (scaling beyond hand-tuned CV)

| Component | First version (no data) | With data |
|---|---|---|
| Part segmentation / presence | Problem 1 cues (shape NCC + peer consistency) | Instance segmentation (YOLOv8-seg / Mask R-CNN) trained on **synthetic renders from the CAD** with domain randomisation (materials, lights, backgrounds), then fine-tuned on a few hundred real photos |
| Pose | markers + PnP + render-and-compare | learned keypoints (PVNet-style) or a FoundationPose-style render-and-compare network |
| Appearance matching | colour/texture histograms | self-supervised embeddings (DINOv2) of part crops: photo vs reference photo instances |
| Thresholds | set by inspection | calibrated on a labelled validation set (target precision for FAIL), monitored for drift |

The CAD is a free label generator. Every render comes with perfect masks, depth and poses, so the
synthetic-to-real route needs no manual annotation to get started.

## 4. Deployment sketch

* **Station:** fixed camera on a rigid mount with diffuse lighting, plus marker plate on the fixture.
  Calibrate once per shift (checkerboard) and verify each run with the markers.
* **Compute:** one CPU box is enough for the classical path (Problem 1 plus the placement prototype runs
  in ~5–6 s per 12 MP photo on a laptop CPU, see README; parallelising per part would cut that). A small GPU
  helps once learned models are in.
* **Interfaces:** CLI/REST `POST /inspect {photo, assembly_id}` → JSON + overlay. CAD renders and part
  trees are cached per assembly revision.
* **Monitoring:** UNCERTAIN rate, FAIL rate per part, alignment score distribution. A rising
  UNCERTAIN rate usually means lighting or the camera moved.

## 5. What the code already contributes (including a working 2-D prototype)

* `align.py`: global CAD→photo registration (2-D homography by ECC on gradient images). This is the
  starting point for step 1 and the fallback when no markers are visible.
* `features.py`: per-part local search over shift, in-plane rotation and scale, and (since the
  upgrade) `refine_pose`, a finer search (scale 0.80–1.20, ±5°, sub-pixel peak) for each PRESENT part.
* `placement.py` **(working prototype of steps 4–6, in 2-D):**
  * removes the smooth leftover misregistration shared by all parts with a robust affine fit
    (least-median-of-squares over all triples of parts, then Tukey-weighted least squares;
    median shift for 3–5 parts);
  * what is left is each part's *residual* offset; size is the part's scale ÷ the photo's median scale;
  * OK / MISPLACED / WRONG_SIZE / UNCERTAIN against tolerances in an optional `placement.json` per
    case, in px, or in mm when a scale reference is given (TestCase2: an M8 bolt head, 13 mm across
    flats);
  * results go into the result JSON (`placement` per part) and the report image.
* `decide.py`: three-way decision with an explicit "don't know" state, the same philosophy as
  PASS / FAIL / REVIEW.

In the sample data, the top-right bolt of `BG_00_TestImage2.png` was digitally moved. The prototype
flags its washer and nut as MISPLACED; the README (Problem 2 prototype section) has the measured
residuals and tolerances.

**What the prototype is not.** It is the 2-D, single-view version of steps 4–6. It has no camera
calibration and no 6-DoF pose, so:
* parts at a different depth than the rest show parallax (`M8_nuts_3` on the main case is UNCERTAIN
  in every photo);
* the global homography (8 DoF) can absorb part of a genuine move in a sparse scene;
* mm values are only valid at the depth of the reference part;
* the tolerances were chosen by looking at the unmodified parts of the 5 photos, with one real
  displaced example, so they are a calibration, not a validated spec.

The full design above (calibrated camera, 6-DoF pose from markers or the CAD, per-part 3-D pose,
tolerances from PMI) removes these limits.

## 6. Assumptions and open questions

* The CAD assembly (mesh plus part tree) is available, not just one rendered view. One fixed render
  cannot be re-posed.
* Tolerances exist somewhere: CAD PMI, drawings, or a table from the quality team.
* For dimension checks finer than about 1 mm, a single 12 MP photo at ~1 m distance is borderline
  (~0.3 mm/px). Close-up views or a measuring camera per critical feature may be needed.
* Hidden parts (24 of 32 in TestCase2 are not visible from that viewpoint) need more views. The
  design supports N cameras and fuses the per-part results across views.
