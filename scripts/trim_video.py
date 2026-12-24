"""Quick OpenCV-based video trim (no ffmpeg required).

Usage:
    python scripts/trim_video.py INPUT OUTPUT START_SEC DURATION_SEC

Example:
    python scripts/trim_video.py demos/taiwan_raw.mp4 demos/taiwan_30s.mp4 900 30
    # trims 30 seconds starting from 15:00 (900 seconds)
"""
import sys
import time
from pathlib import Path

import cv2


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(1)

    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    start_sec = float(sys.argv[3])
    duration_sec = float(sys.argv[4])

    if not in_path.exists():
        sys.exit(f"input not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        sys.exit(f"cannot open: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_f = int(start_sec * fps)
    n_frames = int(duration_sec * fps)

    print(f"Input:  {in_path}  ({w}x{h} @ {fps:.1f} fps)")
    print(f"Trim:   {start_sec}s .. {start_sec + duration_sec}s "
          f"({n_frames} frames)")
    print(f"Output: {out_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))

    t0 = time.time()
    written = 0
    while written < n_frames:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        written += 1
        if written % 200 == 0:
            print(f"  {written}/{n_frames}")

    cap.release()
    writer.release()
    elapsed = time.time() - t0
    out_mb = out_path.stat().st_size / 1024 / 1024
    print(f"Done. Wrote {written} frames in {elapsed:.1f}s "
          f"({out_mb:.1f} MB)")


if __name__ == "__main__":
    main()
