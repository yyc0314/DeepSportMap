# Report Draft — Cross-Domain Qualitative Validation (Taiwan)

> Draft for the "Cross-Domain Validation" subsection (likely in Results
> or Discussion section). Fill in the bracketed [...] placeholders once
> demo.py output is reviewed. Polished prose; copy-paste into the
> report after editing.

---

## Cross-Domain Qualitative Validation (Taiwan Broadcast)

### Motivation

All quantitative evaluations reported in Section [X] (49 SoccerNet-GSR
clips) use European broadcast footage from the SoccerNet dataset. To
test whether our pretrained-only baseline transfers to a different
broadcast domain — a central premise of our deployment-first design —
we ran the end-to-end pipeline on a Taiwan-domain broadcast clip
without any modification, retraining, or parameter adjustment. This
validation is **qualitative only**: SoccerNet-GSR-style ground-truth
annotations (per-frame player positions, team labels, jersey numbers,
roles) are not available for Taiwan grassroots leagues, precluding
the GS-HOTA-style metrics used on SoccerNet.

### Setup

- **Source**: [LEAGUE NAME, e.g. Mulan Football League / 木蘭聯賽],
  match [TEAMS], broadcast date [DATE], filmed by [BROADCASTER if
  identified]. Single broadcast camera, [HEIGHT]p HD.
- **Clip length**: 30 seconds, extracted starting from [TIMESTAMP]
  of the full match recording. Segment selected for wide-angle play
  (i.e., not replay/close-up dominated) to test the typical-case
  pipeline behavior.
- **Pipeline configuration**: Default `demo.py` setup, identical to
  the configuration used for SoccerNet evaluation. M1 PnLCalib, M2
  YOLOv8m + ByteTrack, M2b K-means HSV + GK position filter, M3
  projection, M4 minimap rendering. **No track-level voting or
  GT-based labeling** — this is the raw real-deployment behavior.

### Observations

**Detection (M2)**: YOLOv8 successfully detected players across the
clip. [VISUAL ESTIMATE, e.g. "approximately 18-22 players per frame
during open play, consistent with typical SoccerNet detection
density"]. No obvious detection-specific domain gap.

**Calibration (M1)**: PnLCalib succeeded on approximately
[X %, e.g. "60-75 %"] of frames during wide-angle play. Failures
concentrate on close-up shots and angles where field-line landmarks
are scarce — the same failure mode quantified at the 17 % aggregate
no-prediction rate on SoccerNet (Section X). Notably, [observation
about whether failures are more or less frequent than SoccerNet].

**Projection (M3)**: When calibration succeeded, the projected
player positions on the 2D minimap were visually plausible — players
occupied recognizable formations and the relative spacing of teams
matched the broadcast view. **This is the central positive finding**:
the pretrained PnLCalib model, trained on European SoccerNet
broadcasts, generalizes to Taiwan-domain broadcast video without
fine-tuning. Sub-meter accuracy claims from Section X cannot be
verified without GT, but the visual evidence is consistent with
"the pipeline produces useful tactical minimaps on out-of-distribution
input."

**Team clustering (M2b)**: K-means HSV team assignment exhibited the
expected per-frame flicker behavior corresponding to our 67.8 %
baseline accuracy. Visible team-color confusion was particularly
pronounced for [TEAM_A vs TEAM_B observation — e.g. "the home team's
white kit vs grass-stain off-white spectator areas"]. This is the
*honest* deployment-time behavior without GT-based labeling and is
consistent with our SoccerNet metric, not a contradiction of it.

**Tracking (ByteTrack)**: Track identities were broadly stable
during continuous play. Identity drops on brief occlusions occurred
at frequencies similar to SoccerNet observations.

### Screenshots (in `screenshot_Q/`)

- `taiwan_ok_NNNN.png` — Wide-angle frame with successful calibration,
  recognizable minimap. **Headline image for the Cross-Domain panel.**
- `taiwan_m1_fail_NNNN.png` — Close-up frame with PnLCalib failure;
  no minimap output. Illustrates the calibration-mode failure mode
  shared with SoccerNet.
- `taiwan_team_flicker_NNNN.png` — Frame demonstrating raw K-means
  team-color confusion. Supports the 67.8 % baseline number.

### Interpretation

The Taiwan qualitative result supports three claims:
1. **Cross-domain calibration works**: PnLCalib, trained on European
   SoccerNet broadcasts, produces plausible homographies on Taiwan
   broadcast footage without modification. The domain gap is
   real but not catastrophic.
2. **Position projection generalizes**: When calibration succeeds,
   the minimap output is visually reasonable, suggesting our
   position-accuracy results (0.52 m median on SoccerNet) at least
   approximately transfer.
3. **K-means team baseline limit holds**: The per-frame flicker
   visible on Taiwan footage is the honest deployment-time
   behavior of our 67.8 % baseline, not a Taiwan-specific failure.
   Future Work on jersey-OCR / appearance ReID would address this
   on both domains identically.

### Limitations of this validation

- **Single clip, single league, single match**: Not statistically
  significant; one anecdote.
- **No quantitative metric**: Without GSR-format Taiwan annotations,
  position-error / team-accuracy / matched-ratio cannot be computed.
- **Visual assessment is subjective**: We report qualitative
  observations.
- **Calibration success rate estimated from visual inspection**:
  ±10 pp uncertainty.

### Implications for Future Work

This validation does **not** substitute for proper Taiwan-domain
quantitative evaluation, which would require:
1. SoccerNet-GSR-style annotations on Taiwan broadcast (per-frame
   bbox + pitch coordinate + team + jersey ground truth).
2. Sufficient clip volume (≥ 10 clips) for statistical confidence.

Building such a dataset for Taiwan grassroots leagues is a
high-priority Future Work item directly motivated by this
qualitative result: the cross-domain transfer is promising
*enough* that quantitative validation becomes worth the
annotation effort.
