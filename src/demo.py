"""End-to-end demo: broadcast video -> tactical minimap.

Pipeline per frame:
    1. M1  PnLCalibBridge.get_homography(frame)          -> H (3x3) or None
    2. M2  yolo_bytetrack.detect_and_track(frame)        -> list of detections
    3. M3  projection.homography.project_bboxes(...)     -> add pitch_xy
    4. M4  minimap.pitch_template.render_frame(...)      -> minimap canvas

The final output is the broadcast frame stitched side-by-side with the minimap.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Make src.* importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.pnlcalib_bridge import PnLCalibBridge
from src.detection.yolo_bytetrack import detect_and_track
from src.projection.homography import project_bboxes
from src.minimap.pitch_template import render_frame, MINIMAP_W, MINIMAP_H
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


if __name__ == "__main__":
    # Adjust these paths
    INPUT_VIDEO = r"C:\Dev\SoccerNet\england_epl\2014-2015\2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal\2_720p.mkv"
    from datetime import datetime
    OUTPUT_VIDEO = f"demos/demo_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    process_video(INPUT_VIDEO, OUTPUT_VIDEO, device="cuda:0", display=True)
