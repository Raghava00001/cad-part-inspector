# Bug hunt

Method: `scripts/make_hostile_inputs.py data/testcase2 <dir>` builds 25 case folders, each with one
thing broken or odd. Then `python main.py --case <dir>/<name>` runs on each of them. Expected
behaviour: a clear `INPUT ERROR` with exit code 2 for unusable input, and an honest result (often
UNCERTAIN) for usable but odd input. A raw traceback or a confident wrong answer counts as a bug.

## Hostile / odd inputs and final behaviour

| Input | Result (final code) |
|---|---|
| missing mask file | exit 2, `No mask (Mask_*.bmp / *_Mask.png) found …` |
| corrupt PNG, truncated PNG, text file named `.png` | exit 2, `could not be decoded (corrupt or not really an image)` |
| 0-byte photo | exit 2, `file is empty (0 bytes)` |
| 30×30 px photo | exit 2, `too small … need at least 64px` |
| uniform grey photo | exit 2, `Real photo is blank` |
| JSON: invalid syntax / string StencilValue / duplicate value / empty list | exit 2 with the entry and the reason |
| JSON from another mask (ids not in the mask) | exit 2, `wrong JSON for this mask?` |
| mask all zero / mask of different size / CAD render of different size | exit 2 with sizes |
| JSON with UTF-8 BOM, 1-channel PNG mask, 16-bit photo | handled; same result as the clean case |
| photo at ¼ resolution | resized to the CAD size with a warning; holes still ABSENT, 1 part UNCERTAIN |
| photo = the CAD render itself | all PRESENT (ECC 1.0) |
| random-noise photo, photo rotated 180°, photo cropped to another aspect | all 8 parts UNCERTAIN + warning "could not be registered" (after fix #3) |
| grey-scale photo | warning "Photo has no colour"; 1 of 2 holes UNCERTAIN, **1 still PRESENT** (fix #2 is partial, see below) |
| case folder `ünïcode_ケース` | works (after fix #4) |

## Bugs found, reproduced, fixed and regression-tested

### #1: anti-aliased mask ids create phantom "visible" parts
* **Symptom:** In TestCase2 the raw mask has 22 distinct ids, but only 8 parts are really visible. For example,
  `Small_Washer_2` has 1513 pixels spread as a 1-px streak along the box outline, with a bounding box
  covering the whole box. Treated as visible, it would be judged ABSENT with high confidence.
* **Cause:** the renderer anti-aliases part borders, so border pixels carry unrelated ids.
* **Fix:** `mask.py` applies a morphological opening per id, then keeps only connected components
  ≥ max(150 px, 2·10⁻⁵ of the image). Raw pixel counts stay in the report for hidden parts.
* **Test:** `tests/test_units.py::test_antialias_specks_are_not_visible_parts`

### #2: grey-scale photo made empty holes look like bolts
* **Repro:** `gray_real` case. The two missing plate bolts in TestCase2 were reported **PRESENT**.
* **Cause:** the peer-consistency descriptor was a Lab colour histogram, and the hole-vs-bolt difference
  sat mostly in subtle colour tints. In grey the peer "oddness" of the holes fell from ≈7 to ≈1.1
  (normal is ≈1).
* **Fix:**
  * The descriptor became tint-independent: CLAHE grey histogram, gradient-magnitude histogram and
    radial brightness profile, plus chroma.
  * Grey photos are detected and use their own peer band (0.9–1.3 instead of 1.6–2.2).
  * A warning is added.
* **Result:** partial. On the colour photos the new descriptor separates better than before (present
  ≤ 1.39, missing ≥ 2.26). On the grey TestCase2 photo one hole is now UNCERTAIN, but the other is
  **still PRESENT** (oddness 1.14). This is listed as a known limitation.
* **Test:** `tests/test_pipeline.py::test_greyscale_photo_flagged_and_hole_not_called_present`
  (synthetic scene).

### #3: unregisterable photo gave confident ABSENT calls
* **Repro:** `noise_real` → 8/8 ABSENT at confidence 0.8. `real_rot180` and `real_other_aspect` → 7 ABSENT +
  1 PRESENT. Alignment had silently fallen back to the identity warp.
* **Why it matters:** this is the "silent guess" the brief forbids. The parts were not missing; we
  simply could not tell where they should be.
* **Fix:** if ECC fails for both homography and affine (or gives an implausible warp), every part is
  reported UNCERTAIN, with reason "photo could not be registered to the CAD view" and a warning.
* **Tests:** `tests/test_units.py::test_decide_unregistered_is_never_confident`,
  `tests/test_pipeline.py::test_unregistrable_photo_gives_only_uncertain`

### #4: non-ASCII folder name crashed the run on a Windows console
* **Repro:** `python main.py --case "…/ünïcode_ケース"` with stdout redirected (cp1252) → exit 1,
  `UnicodeEncodeError` while printing the summary, after the result files were already written.
* **Fix:** `main._safe_console()` reconfigures stdout/stderr with `errors="replace"`. Image I/O already
  used `np.fromfile` + `cv2.imdecode` / `cv2.imencode` + `write_bytes`, which work with non-ASCII paths.
* **Tests:** `tests/test_pipeline.py::test_cli_unicode_path_on_cp1252_console` (subprocess with
  `PYTHONIOENCODING=cp1252`, the exact failing setup) and `::test_cli_unicode_case_dir`.

### #5: CAD-side cache gave parts each other's templates (found during upgrade 4)
* **Repro:** the first version of the per-case cache in `features.py` built a cache key named `key`,
  and a loop further down in the same function reused `key` as its loop variable. After the first
  match, every part stored and read its templates under the key `'outline'`, so parts were scored
  against each other's templates (on the real data, washers were matched with nut outlines).
* **Why the first test missed it:** that test compared a cached run with an uncached run for *exact*
  equality. It failed for an unrelated reason (OpenCV SIMD reductions differ in the last digit between
  calls: `struct_at_zero` 0.6204 vs 0.6203), so it was flaky rather than pointing at the bug.
* **Fix:** the cache key is now `ckey`, and nothing else in the function uses that name.
* **Tests:** `tests/test_pipeline.py::test_cad_cache_keys_are_per_part` (structural: every cached
  template key carries its own part name; verified to fail with the bug put back) and
  `::test_cad_cache_gives_same_result` (same statuses; scores equal within 1e-3).

### #6: placement check was not deterministic (found during upgrade 3)
* **Repro:** running the same photo twice in two processes could flip one part between OK and
  UNCERTAIN. Three sources were found, one after the other:
  1. `cv2.estimateAffine2D` with RANSAC draws random samples.
  2. With RANSAC replaced by an exhaustive least-median-of-squares search over point triples, near-ties
     between triples still flipped, because the ECC homography itself varies by ~5e-5 between processes
     (OpenCV threading).
  3. The fine scale search in `refine_pose` uses multi-threaded `matchTemplate`; near-equal scales
     swapped places between runs.
* **Fix:** deterministic LMedS over all triples, then a Tukey-weighted least-squares refinement
  (IRLS), which is a smooth function of the points and so does not flip on tiny changes; the
  placement refinement runs with `cv2.setNumThreads(1)` and restores the previous setting.
* **Tests:** `tests/test_placement.py` checks the statuses on the real photos (TestImage2 bolt washer
  MISPLACED, the original photo free of MISPLACED / WRONG_SIZE) in every CI run.

### #7: `placement.json` was treated as a candidate parts JSON (found in the final run)
* **Repro:** `python main.py --case data/testcase2` after upgrade 3 printed "Several parts JSON
  (*.json) candidates, using 0000.json: ['0000.json', 'placement.json']". The right file was used only
  because `0000.json` sorts first; a case with a parts JSON named e.g. `x_PartNamesToPixelMap.json`
  would have picked `placement.json`.
* **Fix:** `io.discover_case` skips `placement.json` when looking for the parts JSON.
* **Test:** `tests/test_placement.py::test_placement_json_is_not_a_parts_json_candidate` (fails
  without the fix).

## Design issues found during development (not input bugs, but they changed the method)

* **The CAD render's colours carry no meaning.** TestCase2's render uses false colours (pink plate,
  yellow bolts). A first "contrast as predicted by the CAD" cue called the grey side cover ABSENT.
  It was removed: the CAD is now used for **shape only**, and appearance is compared photo-to-photo
  (peers).
* **Bolt heads are spun differently** in the photo than in the CAD. Without the rotation search the
  real bolt heads scored as low as the scribbled-over one. A ±30° rotation search covers every spin
  of a hexagon.
