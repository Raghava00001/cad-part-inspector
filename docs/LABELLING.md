# How the ground truth in `data/labels.json` was made

No labels came with the assignment, so they were made by visual inspection of the photos (zoomed crops
next to the CAD render). Rule: every part that is **visible in the CAD mask** (after mask cleaning, see
`partcheck/mask.py`) is `present` unless it is listed as `absent`. Parts that the CAD mask does not show
from this viewpoint are not judged at all; the tool reports them as "not visible in this CAD view".

| Case / photo | Absent parts | Why |
|---|---|---|
| main / `BG_00.png` | `hex nut … BRep_1.003` | In the CAD render a nut sticks out past the left edge of the front face (left-wall bolt fitted from outside). In the photo nothing sticks out there; a nut is visible *inside* the box at the top-left instead, so the bolt appears to be fitted the other way round. |
| main / `BG_00_TestImage.png` | `large_washer_1`, `hex nut … 1.021`, `… 1.003` | Top-right bolt and washer were painted out (grey patch). Plus the left-edge nut as above. |
| main / `BG_00_TestImage2.png` | `… 1.003` | Top-right bolt was cut and pasted slightly displaced. It **is present**, just off position, which is a Problem 2 matter. |
| main / `BG_00_TestImage3.png` | `hex nut … 1.017`, `… 1.003` | The top-left bolt head is replaced by a scribble: no hex head left, the washer is still there. Labelled *absent* (the part's shape is gone). This label is a judgement call; one could argue "present but defaced". |
| testcase2 / `BG_00.png` | `Bolts_M8_2`, `Bolts_M8_1` | The two top bolts of the slanted plate are missing: empty holes are visible. |

Parts visible per case: main 14 of 32 JSON entries, testcase2 8 of 32. The remaining entries are hidden
behind other parts in that CAD view. Some have a few anti-aliasing pixels in the raw mask; see bug #1 in
`docs/BUG_HUNT.md`.

**Placement labels (added with the Problem 2 prototype).** `BG_00_TestImage2.png` also lists
`displaced: [large_washer_1, hex nut … 1.021]`: the washer and nut of the bolt that was pasted back
off position. Every other present part in every photo is taken as in place. This is the only displaced
example in the data, and synthetic variants of that photo inherit it.

**Caveat:** the decision thresholds were chosen while looking at these same photos, so results on them
are a *calibration* score, not an unbiased test. The synthetic sets (`scripts/evaluate.py`) were
generated afterwards and never used to choose a threshold; see the README for which set was held out
when.
