# DeepSportMap

Real-time tactical minimap for broadcast soccer video. Per-frame camera homography estimation, player detection and tracking, projection to a top-down 2D pitch.

Final project for Sports Technology @ NCKU. Planned to continue as 大三 project.

## Status

Pre-development — repo scaffolding only.

## Team

- 陳映佑 (AN4136102)
- 施巧軒 (P76134155, 學姊)

## Pipeline

1. **Field calibration** — pretrained TVCalib / PnLCalib → 3×3 homography per frame
2. **Player detection + tracking** — YOLOv8 + ByteTrack (pretrained, no fine-tune in v1)
3. **Coordinate transformation** — project bbox foot midpoints to pitch coords via homography
4. **Tactical minimap** — render players on top-down pitch with team colors (K-means on jersey HSV)

## Reference

Original project proposal: [`DeepSportMap.pdf`](./DeepSportMap.pdf)
