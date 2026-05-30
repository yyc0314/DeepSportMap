"""Smoke test: verify each pipeline module loads and runs on a synthetic input.

Run from project root after env install:
    conda activate deepsportmap
    python scripts/smoke_test.py

Exits 0 on success, 1 on any failure. First run is slow because it
downloads YOLOv8m weights (~50MB) and loads PnLCalib weights (~500MB).
"""
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def check(label, fn):
    print(f"  [ ... ] {label}", end="", flush=True)
    try:
        fn()
    except Exception as e:
        print(f"\r  [FAIL ] {label}")
        traceback.print_exc()
        return False
    print(f"\r  [ OK  ] {label}")
    return True


def test_imports():
    from src.calibration.pnlcalib_bridge import PnLCalibBridge   # noqa: F401
    from src.detection.yolo_bytetrack import detect_and_track     # noqa: F401
    from src.projection.homography import image_to_pitch, project_bboxes  # noqa: F401
    from src.minimap.pitch_template import render_frame, draw_pitch        # noqa: F401
    from src.clustering.team_color import TeamClusterer           # noqa: F401


def test_minimap():
    from src.minimap.pitch_template import draw_pitch, MINIMAP_W, MINIMAP_H
    canvas = draw_pitch()
    assert canvas.shape == (MINIMAP_H, MINIMAP_W, 3), f"got shape {canvas.shape}"


def test_projection():
    from src.projection.homography import image_to_pitch
    H = np.eye(3)
    xy = image_to_pitch(100.0, 200.0, H)
    assert xy is not None and len(xy) == 2


def test_clusterer():
    from src.clustering.team_color import TeamClusterer
    c = TeamClusterer(warmup_frames=10)
    assert not c.is_ready


def test_yolo():
    from src.detection.yolo_bytetrack import detect_and_track
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    dets = detect_and_track(frame)
    assert isinstance(dets, list)


def test_pnlcalib():
    # Heaviest check: loads HRNet weights. Use CPU so test works without CUDA.
    from src.calibration.pnlcalib_bridge import PnLCalibBridge
    PnLCalibBridge(device="cpu")


CHECKS = [
    ("imports --all src.* modules",            test_imports),
    ("minimap.draw_pitch returns canvas",      test_minimap),
    ("projection.image_to_pitch round-trip",   test_projection),
    ("clustering.TeamClusterer constructs",    test_clusterer),
    ("detection.detect_and_track (loads YOLO)", test_yolo),
    ("calibration.PnLCalibBridge (loads HRNet, CPU)", test_pnlcalib),
]


def main():
    print("DeepSportMap smoke test")
    print("-" * 60)
    results = [check(label, fn) for label, fn in CHECKS]
    print("-" * 60)
    if all(results):
        print("ALL PASSED")
        sys.exit(0)
    else:
        n_fail = sum(1 for r in results if not r)
        print(f"FAILURES: {n_fail}/{len(results)} checks failed (see traceback above)")
        sys.exit(1)


if __name__ == "__main__":
    main()
