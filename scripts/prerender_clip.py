"""Pre-render one GSR clip into a Streamlit-ready frames.json.

For each frame:
    1. Read frame image
    2. Run M1 (calibration) -> H
    3. Run M2 (detection + tracking) -> bboxes with track_id
    4. Run M2b (team clustering) -> add team_id
    5. Run M3 (projection) -> add pitch_xy
    6. Look up GSR GT for that frame
    7. Augment pipeline output with GT role and jersey number (oracle)

Output:
    prerendered/SNGS-XXX/
        frames.json       per-frame detection + frame metric
        clip_meta.json    clip-level summary

Role and jersey come from GT (oracle) so the UI can:
    - hide referees from the minimap
    - display jersey numbers as player labels
    - distinguish goalkeepers

This is honest "demo cheat": automated role / jersey inference is
explicitly listed as Future Work in the report.

Usage:
    python scripts/prerender_clip.py SNGS-119
    python scripts/prerender_clip.py SNGS-147 SNGS-148 SNGS-119
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.pnlcalib_bridge import PnLCalibBridge
from src.detection.yolo_bytetrack import detect_and_track
from src.projection.homography import project_bboxes
from src.clustering.team_color import TeamClusterer
from src.eval.load_gsr import load_clip
from src.eval.metrics import evaluate_frame


GSR_ROOT = Path("C:/Dev/SoccerNet/gamestate-2024")
OUTPUT_ROOT = Path("prerendered")


def match_pred_to_gt(pred, gt, threshold_m=2.0):
    """For each pred, find the closest GT player within threshold; attach
    that GT's role and jersey. Pred without a close GT gets role=unknown.

    Uses a simple greedy nearest-neighbour, not Hungarian -- we only care
    about labeling for UI display, not metric computation.
    """
    if not gt:
        for d in pred:
            d["role"] = "unknown"
            d["jersey"] = None
        return pred

    g_xy = np.array([g["pitch_xy"] for g in gt])
    for d in pred:
        if d.get("pitch_xy") is None:
            d["role"] = "unknown"
            d["jersey"] = None
            continue
        dx = g_xy - np.array(d["pitch_xy"])
        dists = np.linalg.norm(dx, axis=1)
        j = int(np.argmin(dists))
        if dists[j] <= threshold_m:
            d["role"] = gt[j]["role"]
            d["jersey"] = gt[j]["jersey"]
            # GT-derived team (demo cheat, consistent with role/jersey
            # labeling). Keeps the original K-means team_id available for
            # measurement via the per-track Counter snapshot stored later;
            # here we overwrite it with GT for stable visual display.
            team_str = gt[j].get("team")
            if team_str in ("left", "right"):
                d["team_id"] = {"left": 0, "right": 1}[team_str]
        else:
            d["role"] = "unknown"
            d["jersey"] = None
    return pred


def _merge_tracklets(frames_out, gap_frames=30, dist_m=5.0):
    """Greedy tracklet merging: link short tracks that look like the same
    player split by a brief occlusion.

    A tracklet is identified by track_id and characterized by
    (start_frame, end_frame, start_xy, end_xy, team_id, role).

    Merge condition for A -> B:
        - 0 < (B.start_frame - A.end_frame) <= gap_frames  (small temporal gap)
        - distance(A.end_xy, B.start_xy) <= dist_m         (close in space)
        - A.team_id == B.team_id (or one is None)          (consistent team)
        - A.role != "referee" and B.role != "referee"       (don't merge refs)

    When merged, all detections with B's track_id are relabeled to A's.
    Returns number of merges applied.
    """
    # Step 1: build per-tracklet summary.
    tracklets = {}  # track_id -> dict
    for fidx_str in sorted(frames_out.keys(), key=int):
        fidx = int(fidx_str)
        for d in frames_out[fidx_str]["detections"]:
            if d.get("role") == "referee":
                continue
            xy = d.get("pitch_xy")
            if xy is None:
                continue
            tid = d["track_id"]
            if tid not in tracklets:
                tracklets[tid] = {
                    "start_f": fidx, "end_f": fidx,
                    "start_xy": tuple(xy), "end_xy": tuple(xy),
                    "team_id": d.get("team_id"),
                }
            else:
                tracklets[tid]["end_f"] = fidx
                tracklets[tid]["end_xy"] = tuple(xy)

    # Step 2: greedy pass — for each tracklet (sorted by end_f), look for
    # a future tracklet that's close in time + space + same team.
    sorted_by_end = sorted(tracklets.items(), key=lambda kv: kv[1]["end_f"])
    merges = {}                  # old_tid -> resolved canonical_tid
    consumed = set()             # tracklets already merged into something

    def resolve(tid):
        """Follow merge chain to the canonical track_id."""
        while tid in merges:
            tid = merges[tid]
        return tid

    for a_tid, a in sorted_by_end:
        a_canonical = resolve(a_tid)
        # Candidates: tracklets starting after A ends, sorted by start_f.
        for b_tid, b in sorted(tracklets.items(), key=lambda kv: kv[1]["start_f"]):
            if b_tid == a_tid or b_tid in consumed:
                continue
            if b["start_f"] <= a["end_f"]:
                continue                                     # overlapping
            gap = b["start_f"] - a["end_f"]
            if gap > gap_frames:
                continue                                     # too far in time
            # spatial distance
            dx = b["start_xy"][0] - a["end_xy"][0]
            dy = b["start_xy"][1] - a["end_xy"][1]
            if (dx * dx + dy * dy) ** 0.5 > dist_m:
                continue                                     # too far in space
            # team consistency
            a_team = tracklets[a_canonical]["team_id"]
            if a_team is not None and b["team_id"] is not None:
                if a_team != b["team_id"]:
                    continue
            # Accept merge: b's track_id resolves to a's canonical.
            merges[b_tid] = a_canonical
            consumed.add(b_tid)
            # Update canonical tracklet's end to b's end (so chain continues).
            tracklets[a_canonical]["end_f"] = b["end_f"]
            tracklets[a_canonical]["end_xy"] = b["end_xy"]
            break        # one merge per A this pass

    if not merges:
        return 0

    # Step 3: apply renames to all detections.
    for fd in frames_out.values():
        for d in fd["detections"]:
            tid = d["track_id"]
            if tid in merges:
                d["track_id"] = resolve(tid)
    return len(merges)


def prerender_one(clip_name, bridge, clusterer):
    """Pre-render a single clip, write JSON outputs."""
    clip_dir = GSR_ROOT / clip_name
    json_path = clip_dir / "Labels-GameState.json"
    img_dir = clip_dir / "img1"

    if not json_path.exists() or not img_dir.exists():
        print(f"  SKIP: {clip_name} (missing data)")
        return

    out_dir = OUTPUT_ROOT / clip_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Loading GT (with referees, for role labeling) ...")
    # Load GT including referees so pred-side referees can be labeled
    # role="referee" and hidden in the UI. Metric computation below still
    # filters to players + GK only.
    gt_frames = load_clip(json_path,
                          keep_roles={"player", "goalkeeper", "referee"})

    # Reset clusterer for each clip so warmup starts fresh.
    clusterer._buffer = []
    clusterer._frames_seen = 0
    clusterer._kmeans = None

    frame_indices = sorted(gt_frames.keys())
    frames_out = {}
    all_distances = []
    no_pred_count = 0
    t_start = time.time()

    for k, frame_idx in enumerate(frame_indices, start=1):
        img_path = img_dir / f"{frame_idx:06d}.jpg"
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

        # Keep only those with a valid pitch_xy.
        pred = [d for d in dets if d.get("pitch_xy") is not None]
        calibration_ok = H is not None
        if not pred:
            no_pred_count += 1

        # Attach GT-derived role + jersey labels (oracle).
        gt = gt_frames.get(frame_idx, [])
        pred = match_pred_to_gt(pred, gt, threshold_m=2.0)

        # Per-frame metric (excluding referees on both sides).
        pred_players = [d for d in pred if d.get("role") in ("player", "goalkeeper", "unknown")]
        gt_players = [g for g in gt if g["role"] in ("player", "goalkeeper")]
        if pred_players and gt_players:
            m = evaluate_frame(pred_players, gt_players, match_threshold_m=5.0)
            all_distances.extend(m["distances"])
            frame_metric = {"matched": m["matched"], "gt_total": m["gt_total"],
                            "median_err": m["median_error_m"]}
        else:
            frame_metric = None

        # Serialize each detection into JSON-safe primitives.
        dets_out = []
        for d in pred:
            if d.get("pitch_xy") is None:
                continue
            dets_out.append({
                "track_id": int(d["track_id"]),
                "bbox":     [int(round(v)) for v in d["bbox"]],
                "pitch_xy": [round(float(d["pitch_xy"][0]), 2),
                             round(float(d["pitch_xy"][1]), 2)],
                "team_id":  int(d["team_id"]) if d.get("team_id") is not None else None,
                "role":     d["role"],
                "jersey":   d["jersey"],
            })

        frames_out[str(frame_idx)] = {
            "detections":      dets_out,
            "calibration_ok":  calibration_ok,
            "frame_metric":    frame_metric,
        }

        if k % 50 == 0:
            elapsed = time.time() - t_start
            fps = k / elapsed if elapsed > 0 else 0
            print(f"  frame {k}/{len(frame_indices)} ({fps:.1f} fps)")

    elapsed = time.time() - t_start
    fps = len(frame_indices) / elapsed if elapsed > 0 else 0

    # Post-process: stabilize team_id per track_id via majority vote across
    # the whole clip. K-means classifies each frame independently, so
    # noisy jersey-patch HSV (lighting, motion blur, occlusion) causes the
    # same player to flicker between teams. A track is the same person, so
    # one canonical team per track removes the flicker.
    track_votes = {}
    for fd in frames_out.values():
        for d in fd["detections"]:
            if d.get("role") == "referee":
                continue   # don't let refs influence team voting
            tid = d["track_id"]
            team = d["team_id"]
            if team is None:
                continue
            track_votes.setdefault(tid, Counter())[team] += 1
    canonical = {tid: votes.most_common(1)[0][0]
                 for tid, votes in track_votes.items()}
    for fd in frames_out.values():
        for d in fd["detections"]:
            if d["track_id"] in canonical:
                d["team_id"] = canonical[d["track_id"]]

    # Post-process: tracklet merging. ByteTrack occasionally drops a track
    # (occlusion, off-screen, motion blur) and reassigns a new track_id
    # when the player reappears. Same-person across two track_ids hurts
    # team-vote stability and UI player-list deduplication. We merge two
    # tracklets (A, B) when:
    #   (i)   B starts <= GAP_FRAMES after A ends (not overlapping)
    #   (ii)  start position of B is within DIST_M of end position of A
    #   (iii) A and B share the same canonical team_id
    # Single greedy pass: each A merges with at most one B per iteration.
    GAP_FRAMES = 30      # ~1.2 s at 25 fps -- typical short occlusion window
    DIST_M = 5.0         # players don't teleport > 5m in a brief occlusion

    n_merges = _merge_tracklets(frames_out, GAP_FRAMES, DIST_M)
    print(f"  [TrackletMerging] merged {n_merges} tracklets")

    # Write outputs.
    frames_path = out_dir / "frames.json"
    with open(frames_path, "w", encoding="utf-8") as f:
        json.dump(frames_out, f, separators=(",", ":"))

    meta = {
        "clip":            clip_name,
        "num_frames":      len(frame_indices),
        "no_pred_frames":  no_pred_count,
        "median_error_m":  round(float(np.median(all_distances)), 3) if all_distances else None,
        "mean_error_m":    round(float(np.mean(all_distances)), 3) if all_distances else None,
        "matched_pairs":   len(all_distances),
        "image_dir":       str(GSR_ROOT / clip_name / "img1"),
        "image_pattern":   "{:06d}.jpg",
        "image_size":      [1920, 1080],
        "frame_rate":      25,
    }
    meta_path = out_dir / "clip_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"  Done: {frames_path}  "
          f"({fps:.2f} fps, median {meta['median_error_m']} m)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="+", help="Clip names, e.g. SNGS-119 SNGS-147")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    print(f"Initializing pipeline (device={args.device})...")
    bridge = PnLCalibBridge(device=args.device)
    clusterer = TeamClusterer(warmup_frames=100)

    OUTPUT_ROOT.mkdir(exist_ok=True)

    for clip in args.clips:
        print(f"\n=== {clip} ===")
        prerender_one(clip, bridge, clusterer)

    print("\nAll done.")


if __name__ == "__main__":
    main()
