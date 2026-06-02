"""Run our pipeline on one GSR clip and report position-error metrics vs GT.

For each frame in the clip:
    1. Read frame image from img1/000XXX.jpg
    2. Run M1 (calibration) -> H
    3. Run M2 (detection + tracking) -> bboxes with track_id
    4. Run M3 (projection) -> add pitch_xy to each detection
    5. Compare predicted pitch_xy vs GSR GT via evaluate_frame
    6. Accumulate distances + counts

Print clip-level summary:
    - median position error (m) across all matched pairs
    - mean matched ratio (matched / gt_total per frame, averaged)
    - frame skip counts (no H / no GT / no image)
    - pipeline FPS

Usage:
    python scripts/eval_one_clip.py SNGS-147 --max-frames 100
    python scripts/eval_one_clip.py SNGS-021 --device cpu --threshold 5
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.pnlcalib_bridge import PnLCalibBridge
from src.detection.yolo_bytetrack import detect_and_track
from src.projection.homography import project_bboxes
from src.eval.load_gsr import load_clip
from src.eval.metrics import evaluate_frame


GSR_ROOT = Path("C:/Dev/SoccerNet/gamestate-2024")


def predict_frame(frame, bridge):
    """M1 + M2 + M3 on one frame. Returns list of {'pitch_xy': (X, Y), ...}.

    Returns [] if calibration fails or no detections project to the pitch.
    """
    H = bridge.get_homography(frame, use_fallback=True)
    if H is None:
        return []
    dets = detect_and_track(frame)
    dets = project_bboxes(dets, H)
    return [d for d in dets if d.get("pitch_xy") is not None]


def evaluate_clip(clip_name, device, max_frames, threshold, max_persist_frames=30):
    clip_dir = GSR_ROOT / clip_name
    json_path = clip_dir / "Labels-GameState.json"
    img_dir = clip_dir / "img1"

    if not json_path.exists():
        sys.exit(f"GT JSON not found: {json_path}")
    if not img_dir.exists():
        sys.exit(f"Frame dir not found: {img_dir}")

    print(f"[1/3] Loading GT from {json_path.name}")
    gt_frames = load_clip(json_path)
    print(f"      GT covers {len(gt_frames)} frames")

    print(f"[2/3] Initializing pipeline (device={device}, "
          f"H-fallback={max_persist_frames} frames)")
    bridge = PnLCalibBridge(device=device, max_persist_frames=max_persist_frames)

    frame_indices = sorted(gt_frames.keys())
    if max_frames:
        frame_indices = frame_indices[:max_frames]

    print(f"[3/3] Evaluating {len(frame_indices)} frames (threshold={threshold}m)\n")

    # Accumulators
    all_distances = []          # every matched-pair distance across the clip
    per_frame_match_ratio = []  # matched/gt_total per evaluable frame
    counts = {"evaluated": 0, "no_image": 0, "no_pred": 0, "no_gt": 0}

    t_start = time.time()

    for k, frame_idx in enumerate(frame_indices, start=1):
        img_path = img_dir / f"{frame_idx:06d}.jpg"
        if not img_path.exists():
            counts["no_image"] += 1
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            counts["no_image"] += 1
            continue

        pred = predict_frame(frame, bridge)
        gt = gt_frames[frame_idx]

        if not gt:
            counts["no_gt"] += 1
            continue
        if not pred:
            counts["no_pred"] += 1
            # still count this against matched_ratio
            per_frame_match_ratio.append(0.0)
            continue

        m = evaluate_frame(pred, gt, match_threshold_m=threshold)
        all_distances.extend(m["distances"])
        per_frame_match_ratio.append(m["matched"] / m["gt_total"])
        counts["evaluated"] += 1

        if k % 25 == 0:
            elapsed = time.time() - t_start
            fps = k / elapsed if elapsed > 0 else 0
            print(f"  frame {k}/{len(frame_indices)}  ({fps:.1f} fps)")

    elapsed = time.time() - t_start
    fps = len(frame_indices) / elapsed if elapsed > 0 else 0

    # Clip-level summary
    print("\n" + "=" * 60)
    print(f"Clip: {clip_name}")
    print(f"  Frames evaluated:    {counts['evaluated']} / {len(frame_indices)}")
    print(f"  Frames no image:     {counts['no_image']}")
    print(f"  Frames pred empty:   {counts['no_pred']}  (calibration or detection failed)")
    print(f"  Frames GT empty:     {counts['no_gt']}")
    if all_distances:
        print(f"\n  Median position error: {np.median(all_distances):6.2f} m")
        print(f"  Mean   position error: {np.mean(all_distances):6.2f} m")
        print(f"  Total matched pairs:   {len(all_distances)}")
    else:
        print("\n  No matched pairs across the clip (nothing within threshold).")
    if per_frame_match_ratio:
        print(f"  Mean matched ratio:    {np.mean(per_frame_match_ratio):.1%}  (per frame)")
    print(f"\n  Pipeline throughput:   {fps:.2f} FPS")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate pipeline against GSR GT for one clip")
    parser.add_argument("clip", help="Clip name, e.g. SNGS-147")
    parser.add_argument("--device", default="cuda:0", help="Torch device (cuda:0 or cpu)")
    parser.add_argument("--max-frames", type=int, default=100,
                        help="Limit number of frames (default 100 for quick smoke; 0 = all)")
    parser.add_argument("--threshold", type=float, default=5.0,
                        help="Match-distance threshold in meters (default 5.0)")
    parser.add_argument("--max-persist-frames", type=int, default=30,
                        help="H fallback duration in frames (default 30; pass 0 to "
                             "disable fallback for ablation comparison)")
    args = parser.parse_args()

    max_f = args.max_frames if args.max_frames > 0 else None
    evaluate_clip(args.clip, device=args.device, max_frames=max_f,
                  threshold=args.threshold,
                  max_persist_frames=args.max_persist_frames)


if __name__ == "__main__":
    main()
