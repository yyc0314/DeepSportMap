# DeepSportMap

Real-time tactical minimap for broadcast soccer video. Per-frame camera homography estimation, player detection and tracking, projection to a top-down 2D pitch.

## Status

Pre-development — repo scaffolding only.

## Pipeline

1. **Field calibration** — pretrained TVCalib / PnLCalib → 3×3 homography per frame
2. **Player detection + tracking** — YOLOv8 + ByteTrack (pretrained, no fine-tune in v1)
3. **Coordinate transformation** — project bbox foot midpoints to pitch coords via homography
4. **Tactical minimap** — render players on top-down pitch with team colors (K-means on jersey HSV)

## Reference

Original project proposal: [`DeepSportMap.pdf`](./DeepSportMap.pdf)
