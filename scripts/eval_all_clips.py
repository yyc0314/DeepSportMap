"""Run evaluation across multiple GSR clips, write results to CSV.

For each clip:
    1. Run pipeline on the frames (--max-frames cap, default 100 for speed)
    2. Compare against GT via evaluate_frame
    3. Append one row to the CSV with per-clip metrics

Print an aggregate summary at the end (median of medians, distribution).

Usage:
    # Pick specific clips
    python scripts/eval_all_clips.py SNGS-147 SNGS-021 SNGS-058

    # All 49 clips in C:\\Dev\\SoccerNet\\gamestate-2024\\
    python scripts/eval_all_clips.py --all

    # Limit each clip to its first 50 frames (faster smoke run)
    python scripts/eval_all_clips.py --all --max-frames 50

    # Full clips (slow: ~5-7 min per clip on GPU)
    python scripts/eval_all_clips.py --all --max-frames 0

Output: eval_results_YYYYMMDD_HHMMSS.csv in the project root.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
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
    H = bridge.get_homography(frame, use_fallback=True)
    if H is None:
        return []
    dets = detect_and_track(frame)
    dets = project_bboxes(dets, H)
    return [d for d in dets if d.get("pitch_xy") is not None]


def evaluate_one(clip_name, bridge, max_frames, threshold):
    """Evaluate a single clip. Returns a dict suitable for one CSV row."""
    clip_dir = GSR_ROOT / clip_name
    json_path = clip_dir / "Labels-GameState.json"
    img_dir = clip_dir / "img1"

    if not json_path.exists() or not img_dir.exists():
        return {"clip": clip_name, "status": "missing"}

    gt_frames = load_clip(json_path)
    frame_indices = sorted(gt_frames.keys())
    if max_frames:
        frame_indices = frame_indices[:max_frames]

    all_distances = []
    per_frame_match_ratio = []
    no_pred = 0
    evaluated = 0
    t_start = time.time()

    for frame_idx in frame_indices:
        img_path = img_dir / f"{frame_idx:06d}.jpg"
        if not img_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        pred = predict_frame(frame, bridge)
        gt = gt_frames[frame_idx]
        if not gt:
            continue
        if not pred:
            no_pred += 1
            per_frame_match_ratio.append(0.0)
            continue
        m = evaluate_frame(pred, gt, match_threshold_m=threshold)
        all_distances.extend(m["distances"])
        per_frame_match_ratio.append(m["matched"] / m["gt_total"])
        evaluated += 1

    elapsed = time.time() - t_start
    fps = len(frame_indices) / elapsed if elapsed > 0 else 0

    return {
        "clip":              clip_name,
        "status":            "ok",
        "frames":            len(frame_indices),
        "evaluated":         evaluated,
        "no_pred":           no_pred,
        "matched_pairs":     len(all_distances),
        "median_error_m":    round(float(np.median(all_distances)), 3) if all_distances else None,
        "mean_error_m":      round(float(np.mean(all_distances)),   3) if all_distances else None,
        "mean_match_ratio":  round(float(np.mean(per_frame_match_ratio)), 3) if per_frame_match_ratio else None,
        "fps":               round(fps, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate pipeline across multiple GSR clips")
    parser.add_argument("clips", nargs="*", help="Clip names (e.g. SNGS-147). Ignored if --all.")
    parser.add_argument("--all", action="store_true", help="Evaluate every SNGS-* clip found under GSR_ROOT.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-frames", type=int, default=100,
                        help="Per-clip frame cap (default 100; 0 = all frames)")
    parser.add_argument("--threshold", type=float, default=5.0)
    parser.add_argument("--output", "-o", default=None,
                        help="CSV output path (default: eval_results_<timestamp>.csv)")
    args = parser.parse_args()

    if args.all:
        clip_names = sorted([p.name for p in GSR_ROOT.glob("SNGS-*") if p.is_dir()])
    else:
        clip_names = args.clips
    if not clip_names:
        sys.exit("No clips specified. Pass clip names or --all.")

    out_path = Path(args.output) if args.output else Path(
        f"eval_results_{datetime.now():%Y%m%d_%H%M%S}.csv")
    max_f = args.max_frames if args.max_frames > 0 else None

    print(f"Evaluating {len(clip_names)} clip(s); max_frames={max_f}; threshold={args.threshold}m")
    print(f"Output CSV: {out_path}\n")

    print("[init] Loading PnLCalib (one-time)...")
    bridge = PnLCalibBridge(device=args.device)

    # Open CSV and write header.
    fieldnames = ["clip", "status", "frames", "evaluated", "no_pred",
                  "matched_pairs", "median_error_m", "mean_error_m",
                  "mean_match_ratio", "fps"]
    with open(out_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        all_rows = []
        for i, clip in enumerate(clip_names, start=1):
            print(f"[{i}/{len(clip_names)}] {clip} ...", end="", flush=True)
            t0 = time.time()
            try:
                row = evaluate_one(clip, bridge, max_f, args.threshold)
            except Exception as e:
                # Robustness for overnight runs: one bad clip shouldn't kill the loop.
                row = {"clip": clip, "status": f"error: {type(e).__name__}: {e}"}
            writer.writerow(row)
            fcsv.flush()
            all_rows.append(row)
            dt = time.time() - t0
            if row["status"] == "ok":
                print(f"  median={row['median_error_m']}m  match={row['mean_match_ratio']}  "
                      f"({dt:.0f}s)")
            else:
                print(f"  SKIPPED ({row['status']})")

    # Aggregate summary.
    ok_rows = [r for r in all_rows if r["status"] == "ok" and r["median_error_m"] is not None]
    if ok_rows:
        medians = [r["median_error_m"] for r in ok_rows]
        ratios = [r["mean_match_ratio"] for r in ok_rows]
        print("\n" + "=" * 60)
        print(f"Across {len(ok_rows)} clips:")
        print(f"  Median of per-clip median error: {np.median(medians):.2f} m")
        print(f"  Mean   of per-clip median error: {np.mean(medians):.2f} m")
        print(f"  Worst clip median error:         {np.max(medians):.2f} m")
        print(f"  Best clip median error:          {np.min(medians):.2f} m")
        print(f"  Mean matched ratio:              {np.mean(ratios):.1%}")
        print(f"\n  CSV: {out_path}")
        print("=" * 60)


if __name__ == "__main__":
    main()
