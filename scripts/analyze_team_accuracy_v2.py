"""K-means team accuracy with system-level aggregation.

Whereas analyze_team_accuracy.py scores each detection's raw per-frame
K-means team_id independently, this v2 aggregates across the clip:

    (1) Track-level voting:  for each track_id, take the majority vote
        of its raw K-means team_id across the clip; use that voted
        canonical team for all detections of that track.

    (2) Optional tracklet merging (--merge): before voting, link short
        tracklets that look like the same player split by a brief
        occlusion (same logic as prerender_clip.py::_merge_tracklets).
        Larger voting samples per "person" -> more robust majority.

This better reflects the true system-level K-means baseline: the UI
already does (1)+(2), so eval should too.

Usage:
    python scripts/analyze_team_accuracy_v2.py SNGS-119 SNGS-147 SNGS-148
    python scripts/analyze_team_accuracy_v2.py SNGS-119 SNGS-147 SNGS-148 --merge
    python scripts/analyze_team_accuracy_v2.py --all --merge --output team_accuracy_v2_merge.csv
"""
import argparse
import csv
import sys
import time
from collections import Counter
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
MATCH_THRESHOLD_M = 2.0
MERGE_GAP_FRAMES = 30
MERGE_DIST_M = 5.0


def _merge_pairs(pairs, gap_frames=MERGE_GAP_FRAMES, dist_m=MERGE_DIST_M):
    """Greedy tracklet merging on a flat list of pair tuples.

    pairs items: (frame_idx, track_id, team_id_kmeans, pitch_xy, gt_team)
    Returns:
        renamed_pairs (same shape, with track_ids possibly relabeled),
        n_merges
    """
    # Build per-track summary
    tracklets = {}
    for fi, tid, _, pos, _ in pairs:
        if pos is None:
            continue
        if tid not in tracklets:
            tracklets[tid] = {"start_f": fi, "end_f": fi,
                              "start_pos": pos, "end_pos": pos}
        else:
            if fi < tracklets[tid]["start_f"]:
                tracklets[tid]["start_f"] = fi
                tracklets[tid]["start_pos"] = pos
            if fi > tracklets[tid]["end_f"]:
                tracklets[tid]["end_f"] = fi
                tracklets[tid]["end_pos"] = pos

    # Greedy: for each tracklet (sorted by end_f), find a future tracklet to merge.
    sorted_tracks = sorted(tracklets.items(), key=lambda kv: kv[1]["end_f"])
    merges = {}
    consumed = set()

    def resolve(tid):
        while tid in merges:
            tid = merges[tid]
        return tid

    for a_tid, a in sorted_tracks:
        a_canonical = resolve(a_tid)
        for b_tid, b in sorted(tracklets.items(), key=lambda kv: kv[1]["start_f"]):
            if b_tid == a_tid or b_tid in consumed:
                continue
            if b["start_f"] <= a["end_f"]:
                continue
            if b["start_f"] - a["end_f"] > gap_frames:
                continue
            dx = b["start_pos"][0] - a["end_pos"][0]
            dy = b["start_pos"][1] - a["end_pos"][1]
            if (dx * dx + dy * dy) ** 0.5 > dist_m:
                continue
            merges[b_tid] = a_canonical
            consumed.add(b_tid)
            tracklets[a_canonical]["end_f"] = b["end_f"]
            tracklets[a_canonical]["end_pos"] = b["end_pos"]
            break

    if not merges:
        return pairs, 0

    renamed = [(fi, resolve(tid), t, pos, gt) for fi, tid, t, pos, gt in pairs]
    return renamed, len(merges)


def analyze_clip(clip_name, bridge, max_frames=None, do_merge=False):
    """Run pipeline, collect track info, vote per track, score per detection."""
    clip_dir = GSR_ROOT / clip_name
    json_path = clip_dir / "Labels-GameState.json"
    img_dir = clip_dir / "img1"
    if not json_path.exists() or not img_dir.exists():
        print(f"  SKIP: {clip_name} (missing data)")
        return None

    gt_frames = load_clip(json_path, keep_roles={"player", "goalkeeper"})
    clusterer = TeamClusterer(warmup_frames=100)

    pairs = []   # (frame_idx, track_id, team_id_kmeans, pitch_xy, gt_team_str)
    frame_indices = sorted(gt_frames.keys())
    if max_frames:
        frame_indices = frame_indices[:max_frames]

    print(f"  Processing {len(frame_indices)} frames ...")
    t_start = time.time()

    for k, fidx in enumerate(frame_indices, start=1):
        img_path = img_dir / f"{fidx:06d}.jpg"
        if not img_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        H = bridge.get_homography(frame, use_fallback=True)
        dets = detect_and_track(frame)
        if H is not None:
            dets = project_bboxes(dets, H)
        dets = clusterer.process(frame, dets)

        pred = [d for d in dets
                if d.get("pitch_xy") is not None and d.get("team_id") is not None]
        gt = gt_frames[fidx]
        if not pred or not gt:
            continue

        g_xy = np.array([g["pitch_xy"] for g in gt])
        for d in pred:
            dx = g_xy - np.array(d["pitch_xy"])
            dists = np.linalg.norm(dx, axis=1)
            j = int(np.argmin(dists))
            if dists[j] <= MATCH_THRESHOLD_M:
                gt_team = gt[j].get("team")
                if gt_team in ("left", "right"):
                    pairs.append((fidx, int(d["track_id"]),
                                  int(d["team_id"]),
                                  tuple(d["pitch_xy"]),
                                  gt_team))

        if k % 100 == 0:
            print(f"    {k}/{len(frame_indices)}")

    if not pairs:
        print("  No matched detections to score.")
        return None

    n_merges = 0
    if do_merge:
        pairs, n_merges = _merge_pairs(pairs)
        print(f"  Merged {n_merges} tracklets before voting")

    # Track-level vote: canonical team per track_id
    track_votes = {}
    for _, tid, t_km, _, _ in pairs:
        track_votes.setdefault(tid, Counter())[t_km] += 1
    canonical = {tid: vc.most_common(1)[0][0]
                 for tid, vc in track_votes.items()}

    # Score with both mappings, take the better.
    correct_a = sum(1 for _, tid, _, _, gt in pairs
                    if canonical[tid] == (0 if gt == "left" else 1))
    correct_b = sum(1 for _, tid, _, _, gt in pairs
                    if canonical[tid] == (1 if gt == "left" else 0))
    total = len(pairs)
    acc_a = correct_a / total
    acc_b = correct_b / total
    best_acc = max(acc_a, acc_b)
    best_mapping = ("0->left, 1->right" if acc_a >= acc_b
                    else "0->right, 1->left")

    elapsed = time.time() - t_start
    print(f"  Pairs: {total}  Tracks: {len(canonical)}  Merges: {n_merges}")
    print(f"  Track-voted team accuracy: {best_acc:.1%}  (mapping: {best_mapping})")
    print(f"  Elapsed: {elapsed:.0f}s")

    return {
        "clip":         clip_name,
        "n_pairs":      total,
        "n_tracks":     len(canonical),
        "n_merges":     n_merges,
        "accuracy":     best_acc,
        "mapping":      best_mapping,
        "elapsed_sec":  round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Track-voted K-means team accuracy (v2)")
    parser.add_argument("clips", nargs="*",
                        help="Clip names, e.g. SNGS-119. Ignored if --all.")
    parser.add_argument("--all", action="store_true",
                        help="Run on every SNGS-* clip in GSR_ROOT.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Optional cap per clip (default: all frames)")
    parser.add_argument("--merge", action="store_true",
                        help="Apply tracklet merging before voting.")
    parser.add_argument("--output", "-o", default=None,
                        help="CSV output path (default: team_accuracy_v2[_merge]_<ts>.csv)")
    args = parser.parse_args()

    if args.all:
        clip_names = sorted([p.name for p in GSR_ROOT.glob("SNGS-*")
                             if p.is_dir()])
    else:
        clip_names = args.clips
    if not clip_names:
        sys.exit("No clips. Pass clip names or --all.")

    suffix = "_merge" if args.merge else ""
    out_path = Path(args.output) if args.output else Path(
        f"team_accuracy_v2{suffix}_{datetime.now():%Y%m%d_%H%M%S}.csv")

    print(f"Will evaluate {len(clip_names)} clip(s) "
          f"(merge={args.merge}); output -> {out_path}")
    print(f"Initializing pipeline (device={args.device}) ...")
    bridge = PnLCalibBridge(device=args.device)

    fieldnames = ["clip", "n_pairs", "n_tracks", "n_merges",
                  "accuracy", "mapping", "elapsed_sec"]
    with open(out_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        results = []
        for i, clip in enumerate(clip_names, start=1):
            print(f"\n=== [{i}/{len(clip_names)}] {clip} ===")
            try:
                r = analyze_clip(clip, bridge,
                                 max_frames=args.max_frames,
                                 do_merge=args.merge)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                r = None
            if r:
                writer.writerow(r)
                fcsv.flush()
                results.append(r)

    if len(results) >= 2:
        accs = [r["accuracy"] for r in results]
        n_merges_total = sum(r["n_merges"] for r in results)
        print("\n" + "=" * 60)
        print(f"Across {len(results)} clips (merge={args.merge}):")
        print(f"  Mean accuracy:      {np.mean(accs):.1%}")
        print(f"  Median accuracy:    {np.median(accs):.1%}")
        print(f"  Range:              {np.min(accs):.1%} -- {np.max(accs):.1%}")
        print(f"  Below 60%:          {sum(1 for a in accs if a < 0.60)}/{len(accs)}")
        print(f"  Above 80%:          {sum(1 for a in accs if a >= 0.80)}/{len(accs)}")
        print(f"  Total merges:       {n_merges_total}")
        print(f"\n  CSV: {out_path}")
        print("=" * 60)


if __name__ == "__main__":
    main()
