"""Render side-by-side broadcast+minimap MP4 from existing frames.json.

Uses the prerendered per-frame detection data (no GPU / pipeline rerun).
Output is consumed by the Streamlit UI's "Smooth Playback" tab via
st.video for native HTML5 video playback.

Output: prerendered/SNGS-XXX/playback.mp4

Usage:
    python scripts/prerender_video.py SNGS-119 SNGS-147 SNGS-148
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.minimap.pitch_template import draw_pitch, draw_player
from src.clustering.team_color import TEAM_DRAW_COLORS
from src.demo import stitch_side_by_side


PRERENDER_ROOT = Path("prerendered")


def render_minimap(detections):
    """Same look as the UI's minimap: team-colored dots, referees hidden."""
    canvas = draw_pitch()
    for d in detections:
        if d.get("role") == "referee":
            continue
        if d.get("pitch_xy") is None:
            continue
        X, Y = d["pitch_xy"]
        color = TEAM_DRAW_COLORS.get(d.get("team_id"), TEAM_DRAW_COLORS[None])
        draw_player(canvas, X, Y, color=color)
    return canvas


def render_clip_video(clip_name):
    clip_dir = PRERENDER_ROOT / clip_name
    frames_path = clip_dir / "frames.json"
    meta_path = clip_dir / "clip_meta.json"
    if not frames_path.exists():
        print(f"  SKIP: {clip_name} (no frames.json -- run prerender_clip.py first)")
        return

    with open(frames_path, "r", encoding="utf-8") as f:
        frames = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    image_dir = Path(meta["image_dir"])
    pattern = meta["image_pattern"]
    fps = meta.get("frame_rate", 25)

    output_path = clip_dir / "playback.mp4"

    frame_indices = sorted([int(k) for k in frames.keys()])
    n = len(frame_indices)
    print(f"  Rendering {n} frames at {fps} fps -> {output_path}")

    writer = None
    t_start = time.time()
    written = 0

    for k, fidx in enumerate(frame_indices, start=1):
        img_path = image_dir / pattern.format(fidx)
        if not img_path.exists():
            continue
        broadcast = cv2.imread(str(img_path))
        if broadcast is None:
            continue

        detections = frames[str(fidx)]["detections"]
        minimap = render_minimap(detections)
        side_by_side = stitch_side_by_side(broadcast, minimap)

        if writer is None:
            h, w = side_by_side.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h),
            )
        writer.write(side_by_side)
        written += 1

        if k % 100 == 0:
            elapsed = time.time() - t_start
            rate = k / elapsed if elapsed > 0 else 0
            print(f"    {k}/{n}  ({rate:.0f} fps)")

    if writer is not None:
        writer.release()

    size_mb = output_path.stat().st_size / 1024 / 1024 if output_path.exists() else 0
    print(f"  Done: {output_path}  ({written} frames written, {size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Render side-by-side MP4 for the UI Smooth Playback tab")
    parser.add_argument("clips", nargs="+", help="Clip names, e.g. SNGS-119 SNGS-147")
    args = parser.parse_args()

    for clip in args.clips:
        print(f"\n=== {clip} ===")
        render_clip_video(clip)
    print("\nAll done.")


if __name__ == "__main__":
    main()
