"""End-to-end demo: broadcast video -> tactical minimap.

Pipeline per frame:
    1. M1  PnLCalibBridge.get_homography(frame)          -> H (3x3) or None
    2. M2  yolo_bytetrack.detect_and_track(frame)        -> list of detections
    3. M3  projection.homography.project_bboxes(...)     -> add pitch_xy
    4. M4  minimap.pitch_template.render_frame(...)      -> minimap canvas

The final output is the broadcast frame stitched side-by-side with the minimap.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

# Make src.* importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.pnlcalib_bridge import PnLCalibBridge
from src.detection.yolo_bytetrack import detect_and_track
from src.projection.homography import project_bboxes
from src.minimap.pitch_template import render_frame, MINIMAP_W, MINIMAP_H


def stitch_side_by_side(broadcast_frame, minimap_canvas):
    """Resize minimap to match broadcast height and hstack them."""
    bh, bw = broadcast_frame.shape[:2]
    scale = bh / minimap_canvas.shape[0]
    new_w = int(minimap_canvas.shape[1] * scale)
    minimap_resized = cv2.resize(minimap_canvas, (new_w, bh))
    return np.hstack([broadcast_frame, minimap_resized])


def process_video(input_path, output_path, device="cuda:0", display=False):
    bridge = PnLCalibBridge(device=device)

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        H = bridge.get_homography(frame)
        dets = detect_and_track(frame)
        if H is not None: 
            dets = project_bboxes(dets, H)
        canvas = render_frame(dets)
        out_frame = stitch_side_by_side(frame, canvas)

        if writer is None:
            h, w = out_frame.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        writer.write(out_frame)

        if display:
            cv2.imshow("demo", out_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  frame {frame_idx}/{total_frames}")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. Output saved to {output_path}")


if __name__ == "__main__":
    # Adjust these paths
    INPUT_VIDEO = r"C:\Dev\SoccerNet\england_epl\2014-2015\2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal\2_720p.mkv"
    OUTPUT_VIDEO = "demo_output.mp4"

    process_video(INPUT_VIDEO, OUTPUT_VIDEO, device="cuda:0", display=True)
