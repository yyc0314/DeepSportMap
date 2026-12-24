# Pipeline Diagram — Drafting Brief for the Poster

> information needed to draw the pipeline architecture
> diagram for the poster. The ASCII version in POSTER_DRAFT.md is a
> placeholder; the final poster diagram should be a clean box-and-arrow
> figure (PowerPoint shapes or Figma).

---

## 1. The 4 boxes (left → right flow)

| # | Box label (English) | Sub-label | What it does (1 line) |
|---|---|---|---|
| **M1** | Field Calibration | PnLCalib (HRNetv2, pretrained) | Detect pitch keypoints + lines, output 3×3 homography per frame |
| **M2** | Detection + Tracking | YOLOv8m + ByteTrack (pretrained) | Detect player bboxes + assign stable track_id |
| **M2b** | Team Assignment | K-means HSV (+ GK filter) | Cluster jersey colors → team_id ∈ {0, 1} |
| **M3** | Coordinate Projection | bbox foot × H⁻¹ | Project image-space foot point to pitch (X, Y) in meters |
| **M4** | Minimap Rendering | OpenCV top-down | Draw team-colored dots on 2D pitch |

> Note: M2 and M2b can be either one box (subdivided) or two stacked
> boxes inside the M2 stage. Stylistic choice.

---

## 2. Input / output annotations on arrows

Between boxes, label what flows:

```
broadcast video
      ▼
   [ M1 ]
      │ 3×3 H (homography)
      ▼
   [ M2 ]
      │ list of detections
      │ {track_id, bbox, team_id}
      ▼
   [ M3 ]
      │ + pitch_xy in meters
      ▼
   [ M4 ]
      ▼
2D tactical minimap
```

---

## 3. Engineering contributions to highlight

Two engineering improvements should be visually called out
(e.g., colored borders, small annotation boxes attached to the
relevant module):

| Improvement | Attached to | One-line label |
|---|---|---|
| **H-persistence fallback (30 frames)** | M1 | "Reuses last good H for ≤ 30 frames on brief failures (+8.3 pp coverage)" |
| **GK position filter** | M2b | "K-means warmup excludes goal-area detections (-4 failure clips of 49)" |

Suggested style: a small rounded-rectangle "engineering" tag
attached to M1 and M2b in a different color than the main flow.

---

## 4. What we have that you can reuse

- ASCII pipeline (POSTER_DRAFT.md, PROJECT_RECAP.md, README.md) —
  for verifying box content
- `figures/kmeans_distribution.png`, etc. — for color palette consistency
- Sample broadcast frames in `prerendered/SNGS-119/img1/` — to crop
  one as input thumbnail
- Sample minimap render — can extract from any prerendered clip
  or from `demos/*.mp4`
- DeepSportMap proposal PDF — has the original pipeline diagram
  (4-module flow) if you want to keep visual consistency with what
  we proposed
