"""K-means team-assignment accuracy vs GSR ground truth.

Runs M2 pipeline (detection + tracking + K-means clustering) on a clip
and compares the K-means team_id to GT team labels. Tries both possible
0↔left mappings and reports the better accuracy (since K-means cluster
indices are arbitrary).

This gives the "honest baseline" number for team assignment, which the
UI hides by using GT-derived team labels. Goes in the report's
Limitations section:
    "K-means HSV clustering achieves X% team accuracy on average;
     UI demo uses GT labels for stable visualization."

Usage:
    python scripts/analyze_team_accuracy.py SNGS-119
    python scripts/analyze_team_accuracy.py SNGS-119 SNGS-147 SNGS-148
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

from src.detection.yolo_bytetrack import detect_and_track
from src.calibration.pnlcalib_bridge import PnLCalibBridge
from src.projection.homography import project_bboxes
from src.clustering.team_color import TeamClusterer
from src.eval.load_gsr import load_clip


GSR_ROOT = Path("C:/Dev/SoccerNet/gamestate-2024")
MATCH_THRESHOLD_M = 2.0  # for matching pred to GT


def analyze_clip(clip_name, bridge, max_frames=None,
                 algorithm="kmeans", dbscan_eps=20.0, dbscan_min_samples=5,
                 color_space="hsv"):
    """Return team-accuracy stats for one clip."""
    clip_dir = GSR_ROOT / clip_name
    json_path = clip_dir / "Labels-GameState.json"
    img_dir = clip_dir / "img1"
    if not json_path.exists():
        print(f"  SKIP: {clip_name} (no GT)")
        return None

    # Load GT (players + GK only, no refs for team comparison).
    gt_frames = load_clip(json_path, keep_roles={"player", "goalkeeper"})

    # Fresh clusterer per clip so warmup starts clean.
    clusterer = TeamClusterer(warmup_frames=100, algorithm=algorithm,
                              dbscan_eps=dbscan_eps,
                              dbscan_min_samples=dbscan_min_samples,
                              color_space=color_space)

    pairs = []   # (kmeans_team_id, gt_team_str) per matched detection
    frame_indices = sorted(gt_frames.keys())
    if max_frames:
        frame_indices = frame_indices[:max_frames]

    print(f"  Processing {len(frame_indices)} frames...")
    t_start = time.time()

    for k, fidx in enumerate(frame_indices, start=1):
        img_path = img_dir / f"{fidx:06d}.jpg"
        if not img_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        # Run M1 + M2 + M2b (we don't override team here; want raw K-means).
        H = bridge.get_homography(frame, use_fallback=True)
        dets = detect_and_track(frame)
        if H is not None:
            dets = project_bboxes(dets, H)
        dets = clusterer.process(frame, dets)

        # Only consider detections with valid pitch_xy.
        pred = [d for d in dets if d.get("pitch_xy") is not None
                                  and d.get("team_id") is not None]
        gt = gt_frames[fidx]
        if not pred or not gt:
            continue

        # Greedy nearest-neighbour match (just for labeling, not metric).
        g_xy = np.array([g["pitch_xy"] for g in gt])
        for d in pred:
            dx = g_xy - np.array(d["pitch_xy"])
            dists = np.linalg.norm(dx, axis=1)
            j = int(np.argmin(dists))
            if dists[j] <= MATCH_THRESHOLD_M:
                gt_team = gt[j].get("team")
                if gt_team in ("left", "right"):
                    pairs.append((d["team_id"], gt_team))

        if k % 100 == 0:
            print(f"    {k}/{len(frame_indices)}")

    elapsed = time.time() - t_start

    if not pairs:
        print(f"  No matched detections to score.")
        return None

    # Two possible cluster -> team mappings; take the better one.
    pred_arr = np.array([p[0] for p in pairs])
    gt_arr = np.array([1 if p[1] == "right" else 0 for p in pairs])  # left=0, right=1

    # Mapping A: cluster 0 -> left (0), cluster 1 -> right (1)
    acc_a = float(np.mean(pred_arr == gt_arr))
    # Mapping B: cluster 0 -> right (1), cluster 1 -> left (0)
    acc_b = float(np.mean(pred_arr != gt_arr))
    best_acc = max(acc_a, acc_b)
    best_mapping = "0->left, 1->right" if acc_a >= acc_b else "0->right, 1->left"

    print(f"  Total matched detections: {len(pairs)}")
    print(f"  K-means team accuracy:    {best_acc:.1%}  (mapping: {best_mapping})")
    print(f"  Elapsed: {elapsed:.0f}s")

    return {
        "clip":         clip_name,
        "n_pairs":      len(pairs),
        "accuracy":     best_acc,
        "mapping":      best_mapping,
        "elapsed_sec":  round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="K-means team-assignment accuracy vs GT")
    parser.add_argument("clips", nargs="*", help="Clip names, e.g. SNGS-119. Ignored if --all.")
    parser.add_argument("--all", action="store_true",
                        help="Run on every SNGS-* clip found under GSR_ROOT.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Optional cap per clip (default: all frames)")
    parser.add_argument("--algorithm", choices=["kmeans", "dbscan"],
                        default="kmeans",
                        help="Clustering algorithm for team assignment")
    parser.add_argument("--dbscan-eps", type=float, default=20.0,
                        help="DBSCAN eps parameter (only if --algorithm dbscan)")
    parser.add_argument("--dbscan-min-samples", type=int, default=5,
                        help="DBSCAN min_samples parameter")
    parser.add_argument("--color-space", choices=["hsv", "lab"], default="hsv",
                        help="Chrominance plane for jersey features: HSV "
                             "(H+S; default) or Lab (a*+b*; perceptually uniform)")
    parser.add_argument("--output", "-o", default=None,
                        help="CSV output (default: team_accuracy_<timestamp>.csv)")
    args = parser.parse_args()

    if args.all:
        clip_names = sorted([p.name for p in GSR_ROOT.glob("SNGS-*") if p.is_dir()])
    else:
        clip_names = args.clips
    if not clip_names:
        sys.exit("No clips. Pass clip names or --all.")

    out_path = Path(args.output) if args.output else Path(
        f"team_accuracy_{datetime.now():%Y%m%d_%H%M%S}.csv")

    print(f"Will evaluate {len(clip_names)} clip(s); output -> {out_path}")
    print(f"Initializing pipeline (device={args.device})...")
    bridge = PnLCalibBridge(device=args.device)

    # Open CSV up-front so partial progress is saved.
    fieldnames = ["clip", "n_pairs", "accuracy", "mapping", "elapsed_sec"]
    with open(out_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        results = []
        for i, clip in enumerate(clip_names, start=1):
            print(f"\n=== [{i}/{len(clip_names)}] {clip} ===")
            try:
                r = analyze_clip(clip, bridge,
                                 max_frames=args.max_frames,
                                 algorithm=args.algorithm,
                                 dbscan_eps=args.dbscan_eps,
                                 dbscan_min_samples=args.dbscan_min_samples,
                                 color_space=args.color_space)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                r = None
            if r:
                writer.writerow(r)
                fcsv.flush()
                results.append(r)

    if len(results) >= 2:
        accs = [r["accuracy"] for r in results]
        print("\n" + "=" * 60)
        print(f"Across {len(results)} clips:")
        print(f"  Mean K-means team accuracy: {np.mean(accs):.1%}")
        print(f"  Median:                     {np.median(accs):.1%}")
        print(f"  Range:                      {np.min(accs):.1%} -- {np.max(accs):.1%}")
        print(f"  Below 60% (poor):           {sum(1 for a in accs if a < 0.60)}/{len(accs)} clips")
        print(f"  Above 80% (good):           {sum(1 for a in accs if a >= 0.80)}/{len(accs)} clips")
        print(f"\n  CSV: {out_path}")
        print("=" * 60)


if __name__ == "__main__":
    main()
