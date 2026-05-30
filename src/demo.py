"""End-to-end demo: broadcast video -> tactical minimap.

Pipeline per frame:
    M1  PnLCalibBridge.get_homography(frame)        -> H (3x3) or None
    M2  yolo_bytetrack.detect_and_track(frame)      -> list of detections
    M3  projection.homography.project_bboxes(...)   -> add pitch_xy
    M4  minimap.pitch_template.render_frame(...)    -> minimap canvas

Output: broadcast frame stitched side-by-side with the minimap, written
to an MP4. A live preview window can be toggled with --no-display.

Usage:
    python src/demo.py --input path/to/broadcast.mkv
    python src/demo.py -i clip.mkv -o out.mp4 --device cpu --no-display
"""
import argparse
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
from src.minimap.pitch_template import render_frame
from src.clustering.team_color import TeamClusterer


def stitch_side_by_side(broadcast_frame, minimap_canvas):
    """Resize minimap to match broadcast height and hstack them."""
    bh, bw = broadcast_frame.shape[:2]
    scale = bh / minimap_canvas.shape[0]
    new_w = int(minimap_canvas.shape[1] * scale)
    minimap_resized = cv2.resize(minimap_canvas, (new_w, bh))
    return np.hstack([broadcast_frame, minimap_resized])


def process_video(input_path, output_path, device="cuda:0", display=False):
    bridge = PnLCalibBridge(device=device)
    clusterer = TeamClusterer(warmup_frames=100)

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    frame_idx = 0
    t_start = time.time()
    t_last_report = t_start

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        H = bridge.get_homography(frame, use_fallback=True)
        dets = detect_and_track(frame)
        if H is not None:
            dets = project_bboxes(dets, H)
        dets = clusterer.process(frame, dets)
        canvas = render_frame(dets)
        out_frame = stitch_side_by_side(frame, canvas)

        if writer is None:
            h, w = out_frame.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        writer.write(out_frame)

        if display:
            display_frame = cv2.resize(out_frame, None, fx=0.5, fy=0.5)
            cv2.imshow("demo", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 30 == 0:
            now = time.time()
            inst_fps = 30 / (now - t_last_report)
            avg_fps = frame_idx / (now - t_start)
            print(f"  frame {frame_idx}/{total_frames}  inst {inst_fps:.2f} fps  avg {avg_fps:.2f} fps")
            t_last_report = now

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    avg_fps = frame_idx / elapsed if elapsed > 0 else 0
    print(f"\nDone. Output saved to {output_path}")
    print(f"Processed {frame_idx} frames in {elapsed:.1f}s = {avg_fps:.2f} FPS")


def main():
    parser = argparse.ArgumentParser(description="DeepSportMap: broadcast -> tactical minimap demo")
    parser.add_argument("--input", "-i", required=True,
                        help="Path to input broadcast video (mkv/mp4/avi)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output MP4 path (default: demos/demo_YYYYMMDD_HHMMSS.mp4)")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device, e.g. cuda:0 or cpu (default: cuda:0)")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable the live preview window")
    args = parser.parse_args()

    output_path = args.output or f"demos/demo_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    process_video(args.input, output_path, device=args.device, display=not args.no_display)


if __name__ == "__main__":
    main()
